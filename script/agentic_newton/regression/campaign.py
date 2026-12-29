"""Run the recorded wins from regression_cases.json in fresh, isolated simulation workspaces."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from audit import CASES, compare, require

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MANIFEST = json.loads(CASES.read_text())["cases"]


def read(path):
    return json.loads(path.read_text())


def decode(path):
    value = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=nb_read_frames,width,height,duration", "-of", "json", path],
                           check=True, text=True, capture_output=True)
    stream, = json.loads(value.stdout)["streams"]
    require(not value.stderr and int(stream["nb_read_frames"]) > 1, f"incomplete video {path}")
    return stream


def matched(root, pilot):
    device = compare(pilot)
    require(device["passed"], "pilot incomplete")
    name = "g1_pick_place_local"
    trials = []
    for folder in (root / "control", pilot):
        meta = read(folder / (name + "_meta.json"))
        judge = meta["measures"]
        stream = decode(folder / (name + "_clean.mp4"))
        require(int(stream["nb_read_frames"]) == meta["frames"], "frame count mismatch")
        trials.append(dict(path=str(folder), video=stream, conditions={k: meta[k] for k in
                           ("task", "robot", "seed", "split", "sample_every", "fps", "rtpt_steps")},
                           steps=meta["steps"], time_s=meta["sim_time_s"], wall_s=meta["wall_s"],
                           error_m=judge["target_error_m"], passed=judge["passed"], falls=judge["falls"],
                           released=judge["released"], on_mat=judge["on_mat"], lifted=judge["lifted"]))
    a, b = trials
    require(a["conditions"] == b["conditions"], "different controller settings")
    require((root / "control/inputs.sha256").read_bytes() == (pilot / "inputs.sha256").read_bytes(),
            "different execution code")
    result = dict(controller=a, devices=b, delta={k: b[k] - a[k] for k in ("steps", "time_s", "error_m")})
    (root / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def newton(root, suite):
    require((root / "comparison.json").is_file(), "complete matched comparison first")
    folder = root / suite
    folder.mkdir(exist_ok=True)
    for i, case in enumerate(MANIFEST, 1):
        if case["task"].split("/")[0] != suite:
            continue
        out = folder / f"{i:02}"
        if (out / "verified.json").exists():
            require(read(out / "request.json")["spec"] == case, "manifest changed")
            continue
        print(datetime.now(timezone.utc).isoformat(), i, case["task"], case["seed"], flush=True)
        with (folder / f"{i:02}.log").open("x") as log:
            proc = subprocess.run(["node", HERE / "pilot.mjs", "--case", out, str(i)], cwd=REPO,
                                  stdout=log, stderr=subprocess.STDOUT)
        # Keep a failed task and its video. Stop on infrastructure failures, never silently repeat a trial.
        verdict = read(out / "verdict.json")
        meta = verdict["meta"]
        require(read(out / "request.json")["spec"] == case, "different task")
        require(not verdict.get("deviceError"), "device service failed")
        require(proc.returncode == (0 if verdict["passed"] else 1), "unexpected process exit")
        streams = {}
        for view in ("clean", "pip"):
            stream = decode(out / (meta["name"] + "_" + view + ".mp4"))
            require(int(stream["nb_read_frames"]) == meta["frames"], "incomplete recording")
            streams[view] = stream
        (out / "verified.json").write_text(json.dumps(streams, indent=2))
        print(i, "verified", "judge", meta["passed"], "device", verdict["check"],
              "matched", verdict["matched"], "combined", verdict["passed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", type=Path)
    mode.add_argument("--suite", choices=["vega_wuji", "g1_newton"])
    args = parser.parse_args()
    if args.pilot:
        matched(args.root.resolve(), args.pilot.resolve())
    else:
        newton(args.root.resolve(), args.suite)
