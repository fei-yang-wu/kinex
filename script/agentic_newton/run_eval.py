#!/usr/bin/env python3
"""Dual-robot evaluation and sync vs kinex-async A/B runner for the agentic_newton executive.

Examples (from kinex/):

  # CPU dry run of the A/B on the synthetic stand-in (no GPU, no keys)
  python script/agentic_newton/run_eval.py --backend synthetic --tasks async --mode ab --seeds 0-2

  # Continual learning: one workspace across episodes
  python script/agentic_newton/run_eval.py --tasks pick-place-local --seeds 0-2 \
      --persist-workspace logs/agentic_newton_eval/ws_g1

  # Live kinex-sim graphs (GPU; see habits/live.py)
  python script/agentic_newton/run_eval.py --backend ros --tasks async --mode ab --seeds 1000-1002

Each episode writes episodes/<robot>/<task>/<mode>/seed<k>.json under --out
(default logs/agentic_newton_eval/<run>), and the run writes
<robot>_eval_summary.json and, for --mode ab, ab_summary.json. Records keep
the executive's onboard report apart from "evaluation", the SIMULATION-ONLY
judge (sim_only = true).
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from camera_stream import GateConfig                               # noqa: E402
from grounding import VLMGrounder, make_grounder                  # noqa: E402
from habits.backends import KeyframeHook, make_backend            # noqa: E402
from habits.executive import MODES, PRIMITIVE_PLANS, ExecConfig, Executive, task_graph_nodes   # noqa: E402
from habits.workspace import ContinualLearner, KinexWorkspace     # noqa: E402
from robots import ROBOTS, robot_of_task, select_tasks            # noqa: E402
from video_recorder import LiveEpisodeVideoRecorder               # noqa: E402

KINEX = HERE.parents[1]
DEFAULT_OUT = KINEX / "logs" / "agentic_newton_eval"


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def parse_seeds(text):
    seeds = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def slug(task_id):
    return task_id.split("/")[1]


async def run_episode(task_id, seed, mode, *, backend="synthetic", grounder="offline", grounder_latency_s=.35,
                      vlm_provider=None, vlm_model=None, vlm_effort=None,
                      workspace=None, out=None, keyframes=False, keyframe_steps=(64, 96),
                      record_video=None, run_id="run", backend_options=None, config_overrides=None):
    """One episode: workspace begin -> executive -> judge (SIMULATION-ONLY) -> workspace end -> record."""
    spec = robot_of_task(task_id)
    native = spec.native(task_id)
    episode_id = f"{native}-{mode}-seed{seed}-{run_id}"
    b = make_backend(backend, task_id, seed, **(backend_options or {}))
    executive_plan = "primitive" if native in PRIMITIVE_PLANS else "delegated"
    learner = habit = None
    if workspace is not None:
        learner = ContinualLearner(workspace, spec, task_id, mode, seed, episode_id)
        habit = learner.begin(task_graph_nodes(spec, task_id, executive_plan), f"{task_id} seed {seed} ({mode})")
    params = (habit or {}).get("params", {})
    overrides = dict(config_overrides or {})
    if grounder == "vlm":
        overrides.setdefault("gate", GateConfig(keepalive_s=10.0, rgb_fraction=0.015, depth_fraction=0.08))
        overrides.setdefault("episode_timeout_s", 420.0)
    config = ExecConfig(mode=mode, search_offset_rad=params.get("search_offset_rad"), **overrides)
    frames_dir = None
    if keyframes and out is not None:
        frames_dir = Path(out) / "frames" / spec.name / slug(task_id) / mode / f"seed{seed}"
    hook = KeyframeHook(frames_dir, keyframe_steps) if frames_dir else None
    should_record = (backend == "ros" and out is not None) if record_video is None else bool(record_video)
    video = None
    if should_record and out is not None:
        vdir = Path(out) / "videos" / spec.name / slug(task_id) / mode
        video = LiveEpisodeVideoRecorder(vdir, f"seed{seed}", title=f"Kinex Async | {task_id} (seed={seed})")
    g = make_grounder(grounder, b.clock, grounder_latency_s if backend == "synthetic" else 0.,
                      provider=vlm_provider, model=vlm_model, effort=vlm_effort)
    video_meta = None
    await b.start()
    try:
        executive = Executive(b, g, config, hook, video=video)
        report = await executive.run(task_id)
        judge = await b.judge()          # SIMULATION-ONLY: summaries, never the loops
    finally:
        if video is not None:
            video_meta = video.close()
        await b.close()
    if hook is not None:
        hook.write()
    after = learner.end(report) if learner is not None else None
    if isinstance(g, VLMGrounder):
        grounder_meta = {
            "kind": grounder,
            "provider": g.provider,
            "model": g.model,
            "effort": g.reasoning_effort,
            "calls": g.calls,
            "errors": g.errors,
            "latency_s_mean": float(np.mean(g.latencies_s)) if g.latencies_s else None,
            "latency_s_max": float(np.max(g.latencies_s)) if g.latencies_s else None,
        }
    else:
        grounder_meta = {"kind": grounder, "calls": getattr(g, "calls", None)}
    record = _plain({
        "episode_id": episode_id, "task": task_id, "native_task": native, "robot": spec.name, "seed": seed,
        "mode": mode, "backend": backend, "grounder": grounder, "grounder_meta": grounder_meta,
        "videos": video_meta,
        "executive": report,
        "workspace": None if workspace is None else {"directory": str(workspace.directory),
                                                     "persistent": workspace.persistent, "habit_before": habit,
                                                     "habit_after": after},
        "evaluation": {"sim_only": True, "judge": judge},
        "keyframes": None if hook is None else {"folder": str(frames_dir), "requests": hook.requests},
    })
    if out is not None:
        file = Path(out) / "episodes" / spec.name / slug(task_id) / mode / f"seed{seed}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(record, indent=1))
    return record


def metrics(record):
    """Flat per-episode metrics for summaries (judge fields marked sim_only in the summary)."""
    ex, judge = record["executive"], record["evaluation"]["judge"]
    peak = judge.get("peak_contact_N") or {}
    latencies = ex["interrupt_latency_ms"]
    watcher = ex.get("watcher") or {}
    return {"success": bool(judge.get("passed")), "executive_success": ex["executive_success"],
            "target_error_m": judge.get("target_error_m"),
            "peak_contact_N": max(peak.values()) if peak else None,
            "peak_person_N": peak.get("pedestrian", peak.get("person")),
            "interrupts": len(latencies), "interrupt_latency_ms": float(np.mean(latencies)) if latencies else None,
            "stop_wall_ms": float(np.mean(ex["stop_wall_ms"])) if ex["stop_wall_ms"] else None,
            "grounder_calls": ex["grounder_calls"], "gate_skipped": watcher.get("gate_skipped"),
            "gate_fired": watcher.get("gate_fired"), "duration_s": ex["duration_s"], "wall_s": ex["wall_s"],
            "fresh_frame_ok": ex["fresh_frame_invariant"]["all_ok"],
            "reflex_max_gap_ms": ex["reflex"]["max_gap_ms"] if ex["mode"] == "kinex-async" else None,
            "slip_arrests": ex["slip_arrests"]}


def aggregate(rows):
    out = {"episodes": len(rows)}
    keys = rows[0].keys() if rows else []
    for k in keys:
        values = [r[k] for r in rows if r[k] is not None]
        if not values:
            out[k] = None
        elif isinstance(values[0], bool):
            out[k + "_rate"] = float(np.mean(values))
        else:
            out[k + "_mean"] = float(np.mean(values))
            out[k + "_max"] = float(np.max(values))
    return out


def summarize(records):
    table = {}
    for r in records:
        table.setdefault(r["task"], {}).setdefault(r["mode"], []).append(metrics(r))
    summary = {task: {mode: aggregate(rows) for mode, rows in modes.items()} for task, modes in table.items()}
    ab = {}
    for task, modes in summary.items():
        if set(MODES) <= set(modes):
            s, a = modes["sync"], modes["kinex-async"]
            ab[task] = {"sync": s, "kinex-async": a,
                        "delta": {k: (a.get(k) - s.get(k)) if isinstance(a.get(k), float) and isinstance(s.get(k), float)
                                  else None for k in ("success_rate", "target_error_m_mean", "peak_contact_N_mean",
                                                      "duration_s_mean", "grounder_calls_mean")}}
    return summary, ab


def summarize_dir(out):
    """Rebuild the summaries from every episode JSON under out/episodes."""
    out = Path(out)
    records = [json.loads(f.read_text()) for f in sorted((out / "episodes").rglob("*.json"))]
    summary, ab = summarize(records)
    for robot in ROBOTS:
        mine = {t: v for t, v in summary.items() if robot_of_task(t).name == robot}
        if mine:
            backend = sorted({r["backend"] for r in records if r["robot"] == robot})
            doc = {"robot": robot, "backend": backend, "episodes": sum(len(m) for m in mine.values()),
                   "note": "success, target_error_m and peak_contact_N come from the SIMULATION-ONLY judge",
                   "tasks": mine}
            (out / f"{robot}_eval_summary.json").write_text(json.dumps(_plain(doc), indent=1))
    if ab:
        (out / "ab_summary.json").write_text(json.dumps(_plain({"ab": ab}), indent=1))
    return summary, ab


async def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", choices=("g1", "vega", "both"), default="g1")
    p.add_argument("--tasks", default="async", help="comma list: task id, native name, suite or all")
    p.add_argument("--seeds", default="0")
    p.add_argument("--mode", choices=(*MODES, "ab"), default="ab")
    ws = p.add_mutually_exclusive_group()
    ws.add_argument("--clean", action="store_true", help="fresh Kinex workspace per episode (default)")
    ws.add_argument("--persist-workspace", type=Path, help="one Kinex workspace across episodes")
    ws.add_argument("--no-workspace", action="store_true", help="skip Kinex stores (pure executive)")
    p.add_argument("--backend", choices=("synthetic", "ros"), default="synthetic")
    p.add_argument("--grounder", choices=("offline", "vlm"), default="offline")
    p.add_argument("--vlm-provider", default="codex", help="codex | gemini | openai | ollama")
    p.add_argument("--vlm-model", default="gpt-6.3-astra")
    p.add_argument("--vlm-effort", default="low", help="codex model_reasoning_effort")
    p.add_argument("--grounder-latency-s", type=float, default=.35, help="synthetic backend: modelled VLM latency")
    p.add_argument("--camera-scale", type=float, default=.5, help="synthetic camera resolution scale")
    p.add_argument("--slip-after-pick-s", type=float, default=None, help="synthetic: inject a slip")
    p.add_argument("--keyframes", action="store_true", help="record OVRTX RTPT keyframe requests")
    p.add_argument("--keyframe-steps", default="64,96")
    p.add_argument("--record-video", dest="record_video", action="store_true", default=None)
    p.add_argument("--no-record-video", dest="record_video", action="store_false")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--summary-name", default=None, help="default <robot>_eval_summary.json")
    p.add_argument("--instruction", default=None, help="ros backend: the task instruction (kinex-sim describe)")
    p.add_argument("--summarize", type=Path, default=None, help="only rebuild the summaries of a run directory")
    args = p.parse_args(argv)
    if args.summarize:
        summarize_dir(args.summarize)
        return []

    robots = ("g1", "vega") if args.robot == "both" else (args.robot,)
    tasks = []
    for robot in robots:
        for selector in args.tasks.split(","):
            try:
                tasks.extend(t for t in select_tasks(robot, selector) if t not in tasks)
            except KeyError:
                if args.robot != "both":
                    raise
    if not tasks:
        raise SystemExit(f"no task matches {args.tasks}")
    modes = MODES if args.mode == "ab" else (args.mode,)
    seeds = parse_seeds(args.seeds)
    out = args.out or DEFAULT_OUT / f"{args.backend}-{args.run_id}"
    out.mkdir(parents=True, exist_ok=True)
    persistent = KinexWorkspace.persist(args.persist_workspace) if args.persist_workspace else None
    records = []
    for task in tasks:
        for mode in modes:
            for seed in seeds:
                if args.no_workspace:
                    workspace = None
                elif persistent is not None:
                    workspace = persistent
                else:
                    workspace = KinexWorkspace.clean(out / "workspaces", f"{slug(task)}-{mode}-seed{seed}")
                options = {"camera_scale": args.camera_scale, "slip_after_pick_s": args.slip_after_pick_s} \
                    if args.backend == "synthetic" else {"instruction": args.instruction}
                record = await run_episode(task, seed, mode, backend=args.backend, grounder=args.grounder,
                                           grounder_latency_s=args.grounder_latency_s,
                                           vlm_provider=args.vlm_provider, vlm_model=args.vlm_model,
                                           vlm_effort=args.vlm_effort,
                                           workspace=workspace, out=out,
                                           keyframes=args.keyframes,
                                           keyframe_steps=tuple(int(s) for s in args.keyframe_steps.split(",")),
                                           record_video=args.record_video,
                                           run_id=args.run_id, backend_options=options)
                m = metrics(record)
                print(f"{task} {mode} seed={seed} success={m['success']} exec={m['executive_success']} "
                      f"err={m['target_error_m']} peak={m['peak_contact_N']} interrupts={m['interrupts']} "
                      f"latency_ms={m['interrupt_latency_ms']} calls={m['grounder_calls']} "
                      f"sim_s={m['duration_s']:.1f} wall_s={m['wall_s']:.1f}", flush=True)
                records.append(record)
    summary, ab = summarize(records)
    for robot in robots:
        mine = {t: v for t, v in summary.items() if robot_of_task(t).name == robot}
        if not mine:
            continue
        name = args.summary_name or f"{robot}_eval_summary.json"
        doc = {"robot": robot, "backend": args.backend, "grounder": args.grounder, "run_id": args.run_id,
               "seeds": seeds, "modes": list(modes),
               "workspace": "persist" if persistent else ("none" if args.no_workspace else "clean"),
               "note": "success, target_error_m and peak_contact_N come from the SIMULATION-ONLY judge",
               "tasks": mine}
        (out / name).write_text(json.dumps(_plain(doc), indent=1))
    if ab:
        (out / "ab_summary.json").write_text(json.dumps(_plain({"backend": args.backend, "seeds": seeds, "ab": ab}),
                                                        indent=1))
    print(f"wrote {out}")
    return records


if __name__ == "__main__":
    asyncio.run(main())
