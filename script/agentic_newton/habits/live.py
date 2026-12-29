#!/usr/bin/env python3
"""Live evaluation on kinex-sim graphs (GPU): launch, control, judge, stop; at most N graphs at a time.

For each (task, seed, mode) episode:

  1. wait until nvidia-smi reports at least --min-free-mib free and fewer than
     --max-concurrent of this orchestrator's graphs run (the GPU is shared);
  2. `kinex-sim launch TASK --seed S --execution-mode realtime --detach --json`;
  3. read the instruction (`kinex-sim describe --domain-id D --json`);
  4. run the controller (run_eval.py --backend ros) in the Kinex ROS Jazzy
     Python project on the run's ROS domain: rclpy, SciPy, custom_interfaces;
  5. `kinex-sim stop RUN_ID`, always.

Then it aggregates every episode JSON into <robot>_eval_summary.json and
ab_summary.json (run_eval.py --summarize). Run with the kinex-sim CLI on PATH:

  python script/agentic_newton/habits/live.py --tasks async --mode ab --seeds 1000-1002 \
      --out logs/agentic_newton_eval/live-ab
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from robots import ROBOTS, select_tasks   # noqa: E402

AGENTIC = ROOT.parents[2]
KINEX_PY = Path(os.environ.get("AGENTIC_KINEX_PYTHON_PROJECT",
                               AGENTIC / "kinex-sim/.workspaces/halo-door/.kinex/python"))
PIXI = os.environ.get("PIXI", str(Path.home() / ".pixi/bin/pixi"))
_lock = threading.Lock()
_launch = threading.Lock()      # one launch at a time: the next VRAM check sees the previous graph's memory
_running = 0


def gpu_free_mib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return min(int(v) for v in out.split())


def acquire_gpu_slot(min_free_mib, max_concurrent, log, poll_s=15.):
    """Block until a slot is free and the GPU has min_free_mib; returns once this caller holds a slot."""
    global _running
    while True:
        with _lock:
            free = gpu_free_mib()
            if _running < max_concurrent and free >= min_free_mib:
                _running += 1
                log(f"gpu slot taken: {free} MiB free, {_running}/{max_concurrent} graphs")
                return
        log(f"waiting for the GPU: {free} MiB free (need {min_free_mib}), {_running}/{max_concurrent} graphs")
        time.sleep(poll_s)


def release_gpu_slot():
    global _running
    with _lock:
        _running -= 1


def kinex_sim(*args, timeout=None):
    out = subprocess.run(["kinex-sim", *args], capture_output=True, text=True, timeout=timeout)
    if out.returncode:
        raise RuntimeError(f"kinex-sim {' '.join(args)}: {out.stderr.strip()[-2000:]}")
    return out.stdout


def _json_tail(text):
    for start in range(len(text)):
        if text[start] == "{":
            try:
                return json.loads(text[start:])
            except ValueError:
                continue
    raise ValueError(f"no JSON in {text[-500:]}")


def controller(task, seed, mode, domain, ros_env, out, run_id, instruction, keyframes, timeout_s, log_file,
               grounder="offline", vlm_provider="codex", vlm_model="gpt-6.3-astra", vlm_effort="low",
               persist_workspace=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIXI_", "CONDA_", "AMENT_", "COLCON_"))
           and k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update({k: str(v) for k, v in (ros_env or {}).items() if k in ("RMW_IMPLEMENTATION", "ROS_HOME", "ROS_LOG_DIR")})
    env["ROS_DOMAIN_ID"] = str(domain)
    env.setdefault("HOME", str(Path.home()))
    local_bin = str(Path.home() / ".local/bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{env.get('PATH', '/usr/bin:/bin')}:{local_bin}"
    ws_flag = f"--persist-workspace {persist_workspace}" if persist_workspace else "--no-workspace"
    vlm_flags = (
        f"--grounder {grounder} --vlm-provider {vlm_provider} "
        f"--vlm-model {vlm_model} --vlm-effort {vlm_effort}"
    )
    script = (f"source {KINEX_PY}/ros/install/setup.bash && exec python {ROOT / 'run_eval.py'} --backend ros "
              f"--tasks {task} --seeds {seed} --mode {mode} {ws_flag} --out {out} --run-id {run_id} "
              f"{vlm_flags} --record-video --instruction {json.dumps(instruction)} {'--keyframes' if keyframes else ''}")
    with open(log_file, "w") as log:
        proc = subprocess.run([PIXI, "run", "--frozen", "--manifest-path", str(KINEX_PY / "pixi.toml"), "bash", "-c",
                               script], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s)
    return proc.returncode


def episode(task, seed, mode, args, log):
    tag = f"{task.split('/')[1]}/{mode}/seed{seed}"
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    run = None
    _launch.acquire()
    acquire_gpu_slot(args.min_free_mib, args.max_concurrent, lambda m: log(f"[{tag}] {m}"))
    tp_trace = tp_mp4 = hud_mp4 = pip_mp4 = None
    try:
        try:
            launched = kinex_sim("launch", task, "--seed", str(seed), "--execution-mode", "realtime", "--detach",
                                 "--json", "--timeout", str(args.startup_s), timeout=args.startup_s + 120)
            run = _json_tail(launched)
        finally:
            _launch.release()
        run_id, domain = run.get("run_id") or run.get("id"), run["domain_id"]
        if task.startswith("g1_newton/") and run.get("run_file"):
            vdir = args.out / "videos" / "g1" / task.split("/")[1] / mode
            vdir.mkdir(parents=True, exist_ok=True)
            tp_trace = vdir / f"seed{seed}_third_person_trace.npz"
            tp_mp4 = vdir / f"seed{seed}_third_person.mp4"
            hud_mp4 = vdir / f"seed{seed}_vlm_hud.mp4"
            pip_mp4 = vdir / f"seed{seed}_third_person_pip.mp4"
            cfg_file = Path(run["run_file"]).parent / "third_person_record.json"
            cfg_file.write_text(json.dumps({"trace_out": str(tp_trace), "every": 1}))
        log(f"[{tag}] launched run {run_id} on domain {domain}")
        try:
            description = _json_tail(kinex_sim("describe", "--domain-id", str(domain), "--json", timeout=60))
        except (RuntimeError, ValueError):
            description = {}
        instruction = (description.get("description") or {}).get("instruction") or description.get("instruction") or ""
        started = time.time()
        code = controller(task, seed, mode, domain, run.get("ros_environment"), args.out, args.run_id, instruction,
                          args.keyframes, args.episode_timeout_s, logs / f"{tag.replace('/', '_')}.log",
                          grounder=args.grounder, vlm_provider=args.vlm_provider, vlm_model=args.vlm_model,
                          vlm_effort=args.vlm_effort, persist_workspace=args.persist_workspace)
        log(f"[{tag}] controller exit {code} after {time.time() - started:.0f} s wall")
        return {"task": task, "seed": seed, "mode": mode, "run_id": run_id, "exit": code}
    except Exception as error:      # one failed launch must not stop the others
        log(f"[{tag}] failed: {error}")
        return {"task": task, "seed": seed, "mode": mode, "error": str(error)}
    finally:
        if run is not None:
            try:
                kinex_sim("stop", str(run.get("run_id") or run.get("id")), timeout=180)
            except Exception as error:
                log(f"[{tag}] stop failed: {error}")
        if tp_trace is not None and tp_trace.is_file():
            try:
                log(f"[{tag}] rendering third-person OVRTX video from {tp_trace.name}...")
                native_sh = AGENTIC / "kinex-sim/simulators/g1_newton/native.sh"
                res = subprocess.run(
                    [str(native_sh), str(ROOT / "render_third_person.py"),
                     "--trace", str(tp_trace), "--out", str(tp_mp4), "--fps", str(args.tp_fps),
                     "--every", str(args.tp_every),
                     "--hud", str(hud_mp4), "--pip-out", str(pip_mp4)],
                    capture_output=True, text=True, timeout=2 * args.episode_timeout_s + 600,
                )
                if res.returncode != 0:
                    log(f"[{tag}] third-person render failed ({res.returncode}): {res.stderr.strip()[-1000:]}")
                else:
                    for line in res.stdout.strip().splitlines():
                        log(f"[{tag}] {line}")
            except Exception as error:
                log(f"[{tag}] third-person render error: {error}")
        release_gpu_slot()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", choices=("g1", "vega"), default="g1")
    p.add_argument("--tasks", default="async")
    p.add_argument("--seeds", default="1000")
    p.add_argument("--mode", choices=("sync", "kinex-async", "ab"), default="ab")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", default=time.strftime("live-%Y%m%d-%H%M%S"))
    p.add_argument("--max-concurrent", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=3584)
    p.add_argument("--startup-s", type=int, default=900)
    p.add_argument("--episode-timeout-s", type=int, default=3600)   # wall; the episode budget is robot time
    p.add_argument("--grounder", choices=("offline", "vlm"), default="offline")
    p.add_argument("--vlm-provider", default="codex")
    p.add_argument("--vlm-model", default="gpt-6.3-astra")
    p.add_argument("--vlm-effort", default="low")
    p.add_argument("--persist-workspace", type=Path, default=None)
    p.add_argument("--keyframes", action="store_true")
    p.add_argument("--tp-every", type=int, default=2, help="Render stride within the 50 Hz spectator trace")
    p.add_argument("--tp-fps", type=int, default=25)
    args = p.parse_args(argv)
    from run_eval import parse_seeds, summarize_dir
    tasks = [t for s in args.tasks.split(",") for t in select_tasks(args.robot, s)]
    modes = ("sync", "kinex-async") if args.mode == "ab" else (args.mode,)
    jobs = [(t, s, m) for t in tasks for s in parse_seeds(args.seeds) for m in modes]
    args.out.mkdir(parents=True, exist_ok=True)
    journal = open(args.out / "live.log", "a")

    def log(message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        journal.write(line + "\n")
        journal.flush()
    log(f"{len(jobs)} episodes, at most {args.max_concurrent} graphs, >= {args.min_free_mib} MiB free per launch")
    with ThreadPoolExecutor(args.max_concurrent) as pool:
        results = list(pool.map(lambda job: episode(*job, args, log), jobs))
    (args.out / f"live_runs_{args.robot}.json").write_text(json.dumps(results, indent=1))
    summarize_dir(args.out)
    log("done")
    return results


if __name__ == "__main__":
    main()
