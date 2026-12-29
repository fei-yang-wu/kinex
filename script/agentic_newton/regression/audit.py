"""Offline comparison. Only the native evaluator can declare a task pass."""
import argparse
import json
import math
from pathlib import Path
import subprocess

CASES = Path(__file__).resolve().parents[3] / "experimental/tests/regression_cases.json"


def require(test, message):
    if not test:
        raise ValueError(message)


def approaches(folder, episode):
    if not (folder / "devices.jsonl").is_file():
        return [], False
    trace = [json.loads(line) for line in (folder / "devices.jsonl").read_text().splitlines()]
    require(trace and all(r["episode"] == episode for r in trace), "missing or mixed device evidence")
    checks, pending = [], None
    for event in trace:
        req, result = event["request"], event["result"]
        if req["stage"] == "reserve":
            require(pending is None, "overlapping reservations")
            if not result["allowed"]:
                continue
            plan = result["plan"]
            segment = result["segment"]["active"]
            require(plan["context"] == segment["context"] and plan["context"]["episode_id"] == episode
                    and plan["context"]["scene_revision"] == result["scene"]["revision"], "stale context")
            require(plan["scope"] == segment["scope"] == "support_clearance"
                    and plan["selected"] == "slide" and plan["scores"]["slide"]["feasible"]
                    and segment["segment_m"] == [req["start"], req["goal"]] == plan["points_m"],
                    "command is not the selected slide")
            pending = event
        else:
            require(req["stage"] == "observe" and pending is not None, "unmatched feedback")
            before, proposal = pending["result"], pending["request"]
            require(req["plan_revision"] == before["plan"]["revision"]
                    and req["graph_revision"] == before["graph_revision"], "feedback revision mismatch")
            error = math.dist(req["measured"], proposal["goal"])
            require(math.isclose(error, result["feedback"]["error_m"]), "inconsistent FK error")
            checks.append(dict(start_error_m=math.dist(proposal["measured"], proposal["start"]),
                               end_error_m=error, pocket_margin_m=before["plan"]["scores"]["slide"]["min_clearance_m"],
                               reached=result["allowed"] and result["feedback"]["event"] == "reached"
                               and error <= before["segment"]["active"]["tolerance_m"]))
            pending = None
    device_pass = bool(checks) and pending is None and all(c["reached"] for c in checks) and all(
        row["result"]["allowed"] for row in trace)
    return checks, device_pass


def compare(folder):
    gold = json.loads(CASES.read_text())
    verdict = json.loads((folder / "verdict.json").read_text())
    meta = json.loads((folder / "g1_pick_place_local_meta.json").read_text())
    require(meta == verdict["meta"], "run summary mismatch")
    task, seed, episode = meta["task"], meta["seed"], verdict["episode"]
    require((task, seed) == ("g1_newton/pick-place-local", 0), "unexpected task or seed")
    cases = gold["cases"]
    baseline, = [c for c in cases if c["suite"] == "g1_benchmark" and (c["task"], c["seed"]) == (task, seed)]
    prior_video, = [c for c in gold["additional_video_references"] if (c["task"], c["seed"]) == (task, seed)]
    video = folder / "g1_pick_place_local_clean.mp4"
    count = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)]))
    require(count == meta["frames"] and count > 1, "missing or incomplete spectator recording")
    checks, device_pass = approaches(folder, episode)
    judge = meta["measures"]
    physical = meta["passed"] and judge["passed"] and judge["falls"] == 0 and all(
        judge[key] for key in ("lifted", "placed_on_target", "on_mat", "released"))
    passed = physical and device_pass and verdict["check"] and verdict["passed"]
    prior = {a["source"]: dict(error_m=a["target_error_m"], steps=a["steps"],
                               delta_error_m=judge["target_error_m"] - a["target_error_m"],
                               delta_steps=meta["steps"] - a["steps"]) for a in (baseline, prior_video)}
    return dict(task=task, seed=seed, episode=episode, passed=passed, simulation_judge=physical,
                device_check=device_pass, approaches=checks, falls=judge["falls"], steps=meta["steps"],
                time_s=meta["sim_time_s"], error_m=judge["target_error_m"], references=prior,
                third_person=video.name, decoded_frames=count, historical_cases=len(cases),
                unique_cases=len({(c["task"], c["seed"], c.get("role")) for c in cases}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = compare(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
