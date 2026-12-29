"""Offline-only Newton diagnostics. Never import the evaluator into the controller or agent."""
import json
from itertools import groupby
import math
from pathlib import Path
import sys

from audit_fresh import audit, lines
from campaign import decode, read, require


def project(start, end, yaw):
    dx, dy = end[0] - start[0], end[1] - start[1]
    return dict(forward_m=dx * math.cos(yaw) + dy * math.sin(yaw),
                right_m=dx * math.sin(yaw) - dy * math.cos(yaw))


def recorded_ankles(archive, trace, *, with_clearance=False):
    """Cross-check the spectator recording against the independent post-step log."""
    import numpy as np

    with np.load(archive, allow_pickle=False) as data:
        paths = data["paths"].tolist()
        transforms, times = data["xforms"], data["times_s"]
    count = len(trace) + 1  # frame zero is reset, before the first measurement
    require(transforms.shape == (count, len(paths), 4, 4) and times.shape == (count,) and
            np.allclose(times, np.arange(count) / 50., atol=1e-6, rtol=0), "invalid 50 Hz spectator trace")

    def positions(path):
        return transforms[1:, paths.index(path), 3, :3]

    for key, path in (("base", "/World/Robot/pelvis"), ("cylinder", "/World/Objects/target_object")):
        measured = [row[key][:3] for row in trace]
        require(np.allclose(positions(path), measured, atol=1e-5, rtol=0), f"spectator {key} mismatch")
    feet = {side: transforms[1:, paths.index(f"/World/Robot/{side}_ankle_roll_link")]
            for side in ("left", "right")}
    xyz = {side: frame[:, 3, :3] for side, frame in feet.items()}
    if with_clearance:
        return xyz, {side: sole_clearance(frame) for side, frame in feet.items()}
    return xyz


def sole_clearance(frame):
    """G1 flat-floor evaluation only. USD row vectors, four 5 mm collision spheres."""
    import numpy as np

    centers = np.array([[x, sign*y, -.03, 1.] for x, y in ((-.05, .025), (.12, .03))
                        for sign in (-1, 1)])
    return (frame[:, :, 2] @ centers.T).min(axis=1) - .005


def foot_metrics(ankles, clearance, start, stop, rows):
    import numpy as np

    window = slice(start, stop+1)
    yaw = np.array([row["base"][3] for row in rows])
    delta = (ankles["left"][window] - ankles["right"][window])[:, :2]
    width = delta[:, 1]*np.cos(yaw) - delta[:, 0]*np.sin(yaw)
    result = dict(min_width_m=float(width.min()), crossed_samples=int((width < 0).sum()))
    for side, values in clearance.items():
        height = values[window]
        result[side] = dict(peak_m=float(height.max()), samples_above_1cm=int((height > .01).sum()))
    return result


def stance(rows, plan):
    """Evaluate the same stand-off tolerances during a prefix, including its settling interval."""
    errors = [(math.dist(r["base"][:2], plan["goal_xy_m"]),
               abs(math.remainder(r["base"][3]-plan["goal_yaw_rad"], math.tau))) for r in rows]
    inside = lambda i: errors[i][0] < .08 and errors[i][1] < .08
    windows = []
    for met, indices in groupby(range(len(rows)), inside):
        if met:
            ticks = [rows[i]["tick"]-1 for i in indices]
            windows.append([ticks[0], ticks[-1]])
    return dict(start_xy_m=errors[0][0], start_yaw_deg=math.degrees(errors[0][1]),
                end_xy_m=errors[-1][0], end_yaw_deg=math.degrees(errors[-1][1]),
                in_tolerance_ticks_inclusive=windows)


def summarize(root):
    summary = audit(root)
    meta = read(root / "fresh_meta.json")
    require(meta["task"] == "g1_newton/async-moving-target", "expected moving-pad task")
    require(int(decode(root / "fresh_pip.mp4")["nb_read_frames"]) == meta["frames"], "incomplete inset video")
    trace = lines(root / "offline_carry.jsonl")
    motion = lines(root / "motion.jsonl")
    require(len(trace) == meta["steps"] and all(r["tick"] == i for i, r in enumerate(trace, 1)),
            "missing offline samples")
    archive = root / "fresh_third_person_trace.npz"
    ankles, clearance = recorded_ankles(archive, trace, with_clearance=True) if archive.exists() else ({}, {})
    commands = [i for i, row in enumerate(motion) if row["event"] == "base_command"]
    calls = lines(root / "decisions.jsonl")
    plans = {c["result"]["plan"]["revision"]: c["result"]["plan"] for c in calls
             if c["request"]["stage"] == "base_plan" and c["result"].get("command")}
    segments = []
    for i, dispatch in zip(commands, summary["base_dispatches"], strict=True):
        command = motion[i]
        finish = next((r for r in motion[i+1:] if r["event"] in
                       ("base_feedback", "walk_update", "hold", "walk_end", "error")), None)
        # At each greenlet handoff the command sees the state that the world
        # owner records as tick + 1. Cross-check both poses before using it.
        start = command["tick"]
        stop = finish["tick"] if finish else len(trace)-1
        rows = trace[start:stop+1]
        require(rows and math.dist(rows[0]["base"][:2], command["xy"]) < 1e-5, "start tick mismatch")
        if finish:
            require(math.dist(rows[-1]["base"][:2], finish["xy"]) < 1e-5, "end tick mismatch")
        yaw = rows[0]["base"][3]
        turns = [math.degrees(math.remainder(r["base"][3]-yaw, 2*math.pi)) for r in rows]
        segments.append(dict(**dispatch, start_tick=start, end_tick=stop,
                             stance=stance(rows, plans[dispatch["revision"]]),
                             video_s=[t / (meta["sample_every"] * meta["fps"]) for t in (start, stop)],
                             base=project(rows[0]["base"], rows[-1]["base"], yaw),
                             cylinder=project(rows[0]["cylinder"], rows[-1]["cylinder"], yaw),
                             max_abs_yaw_deg=max(map(abs, turns)), end_yaw_change_deg=turns[-1],
                             min_cylinder_z_m=min(r["cylinder"][2] for r in rows),
                             samples=len(rows), carried=sum(r["carried"] for r in rows),
                             opposed=sum(r["opposed"] for r in rows)))
        if ankles:
            segments[-1]["feet"] = foot_metrics(ankles, clearance, start, stop, rows)
            segments[-1]["ankles"] = {side: project(xyz[start].tolist(), xyz[stop].tolist(), yaw)
                                      for side, xyz in ankles.items()}
    return dict(episode=read(root / "protocol.json")["episode"], simulation_only=True,
                projection="each command's initial pelvis heading, through settling",
                segments=segments, holds=[r for r in motion if r["event"] == "hold"],
                decisions=[d["action"] for d in summary["decisions"]],
                placement_offered=sum("place" in c["request"]["available"] for c in calls
                                      if c["request"]["stage"] == "decide"),
                agent_replanned_in_motion=summary["agent_replanned_in_motion"],
                judge=meta["measures"])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = json.dumps(summarize(folder), indent=2, allow_nan=False)
    (folder / "carry.json").write_text(result + "\n")
    print(result)
