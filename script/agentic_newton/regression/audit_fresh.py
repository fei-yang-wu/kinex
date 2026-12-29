"""Separate measured motion, model decisions, redirects and task outcome in the cold-start pilot."""
import json
import math
from pathlib import Path
from statistics import median
import sys

from campaign import decode, read, require


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def base_dispatches(calls, motion):
    """Cross-check service reservations against the independent adapter trace."""
    sent = [m for m in motion if m["event"] == "base_command"]
    completed = {m["plan_revision"]: m["feedback"] for m in motion if m["event"] == "base_feedback"}
    reservations, outcomes = {}, {}
    for call in calls:
        req, result = call["request"], call["result"]
        if req["stage"] == "base_plan" and result.get("command"):
            plan = result["plan"]
            reservation = result["reservation"]
            active = reservation["active"]
            require(reservation["event"] == "reserved" and reservation["last_revision"] == plan["revision"]
                    and active["context"] == plan["context"] and active["command"] == plan["command"]
                    and active["segment_m"] == plan["points_m"] and active["scope"] == "ground_returns"
                    and active["context"]["episode_id"] == call["episode"]
                    and active["context"]["intent_revision"] == req["graph_revision"],
                    "invalid base reservation")
            require(plan["revision"] not in reservations and result["allowed"] and
                    result["command"] == plan["command"] and plan["scores"][plan["selected"]]["feasible"],
                    "mismatched or duplicate base reservation")
            reservations[plan["revision"]] = plan, req["pad_revision"]
        if req["stage"] in ("base_feedback", "base_cancel"):
            revision = req["plan_revision"]
            require(revision in reservations and revision not in outcomes, "unexpected base feedback")
            feedback = result.get("feedback", result)
            if req["stage"] == "base_feedback":
                require(completed.get(revision) == feedback, "base feedback mismatch")
            outcomes[revision] = feedback["event"]
    require([m["plan_revision"] for m in sent] == list(reservations), "unmatched base dispatch")
    records = []
    for m in sent:
        plan, pad = reservations[m["plan_revision"]]
        require(m["revision"] == pad and m["command"] == plan["command"] and m["selected"] == plan["selected"] and
                m["scene_revision"] == plan["context"]["scene_revision"], "dispatched a different base plan")
        records.append(dict(planner="planner.plan_base", strategy=plan["selected"],
                            revision=plan["revision"], pad=m["revision"], gait=m["command"]["gait"],
                            feedback_source="execution.observe" if plan["revision"] in completed else None,
                            alternatives=list(plan["scores"]), outcome=outcomes.get(plan["revision"], "unverified")))
    return records


def handoff(root, motion, dispatches, obs, result, update):
    """Require uninterrupted recorded gait through a real replacement dispatch."""
    if not update or not update["in_motion"] or result["end"] > update["wall_ms"]:
        return None
    start, pivot = obs["tick"], update["tick"]
    if pivot <= start:
        return None
    old = next((m for m in reversed(motion[:motion.index(update)]) if m["event"] == "base_command"), None)
    new = next((m for m in motion[motion.index(update)+1:] if m["event"] == "base_command"), None)
    if not old or not new or new["tick"] != pivot or new["revision"] != update["revision"]:
        return None
    if not any(d["revision"] == old["plan_revision"] and d["outcome"] == "cancelled" for d in dispatches):
        return None
    path = root / "fresh_third_person_trace.npz"
    if not path.is_file():
        return None
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        phases = data["phases"]
        pelvis = data["xforms"][:, data["paths"].tolist().index("/World/Robot/pelvis"), 3, :2]
    # The motion callback at tick i sees post-step state i+1. A standing
    # frame before the first 5 cm of redirected travel disqualifies the switch.
    stop = next((m["tick"] for m in motion if m["event"] == "walk_end" and m["tick"] >= pivot),
                len(phases)-2)
    end = next((i for i in range(pivot+1, stop+1) if math.dist(pelvis[i+1], update["xy"]) > .05), None)
    if end is None:
        return None
    window = phases[start+1:end+2]
    return dict(request_tick=start, switch_tick=pivot, verified_tick=end,
                cancelled_plan=old["plan_revision"], replacement_plan=new["plan_revision"],
                replacement_gait=new["command"]["gait"], dispatch_gap_ms=new["wall_ms"]-update["wall_ms"],
                phases=sorted(set(window.tolist())), continuous=all(p.startswith("base ") for p in window))


def local_updates(root, calls, motion, dispatches):
    """Correlate confirmed detections, cancellation, publication, dispatch and odometry."""
    plans = {c["result"]["plan"]["revision"]: c["result"]["plan"] for c in calls
             if c["request"]["stage"] == "base_plan" and c["result"].get("command")}
    decisions = {c["request"]["observation"]["tick"]: c["result"] for c in calls
                 if c["request"]["stage"] == "decide" and c["request"]["observation"]["walk_in_flight"]}
    updates = []
    for i, event in enumerate(motion):
        if event["event"] != "local_replan":
            continue
        old = plans[event["cancelled_plan"]]
        require(any(d["revision"] == old["revision"] and d["outcome"] == "cancelled"
                    for d in dispatches), "local change without cancellation")
        require(any(c["request"]["stage"] == "track" and c["result"].get("status") == "confirmed"
                    and c["request"]["observation"]["revision"] == event["revision"]
                    for c in calls), "no confirmed detection")
        require(any(c["request"]["stage"] == "publish_track"
                    and c["request"]["new_revision"] == event["revision"]
                    and c["result"]["belief_revision"] == event["belief_revision"]
                    for c in calls), "missing belief update")
        review = decisions.get(event["request_tick"])
        row = dict(tick=event["tick"], perception_revision=event["revision"],
                   belief_revision=event["belief_revision"], intent_revision=event["graph_revision"],
                   cancelled_plan=old["revision"], dispatched=False, adapted_during_inference=False)
        updates.append(row)
        following = next((m for m in motion[i+1:] if m["event"] in
                          ("base_command", "hold", "walk_end", "local_replan")), None)
        if not following or following["event"] != "base_command":
            continue
        new = plans[following["plan_revision"]]
        require(old["context"]["intent_revision"] == new["context"]["intent_revision"] == event["graph_revision"]
                and old["context"]["belief_revision"] < new["context"]["belief_revision"] == event["belief_revision"]
                and new["context"]["scene_revision"] > old["context"]["scene_revision"]
                and following["revision"] == event["revision"], "invalid local plan context")
        row.update(dispatched=True, replacement_plan=new["revision"], gait=new["command"]["gait"],
                   goal_change_m=math.dist(new["goal_xy_m"], old["goal_xy_m"]),
                   same_tick=following["tick"] == event["tick"],
                   changed_command=new["command"] != old["command"])
        if not review or "end" not in review:
            continue
        begin, end = review["begin"], review["end"]
        samples = []
        for m in motion[motion.index(following)+1:]:
            if m["event"] == "grounding":
                continue  # Sensor timings are not odometry samples or command boundaries.
            if m["wall_ms"] >= end or m["event"] in ("base_command", "base_feedback", "hold", "walk_end"):
                break
            if m["event"] == "walk_sample" and m["revision"] == event["revision"]:
                samples.append(m)
        travel = math.dist(samples[-1]["xy"], following["xy"]) if samples else 0.
        # A displacement alone can include sway or travel away from the command.
        progress = 0.
        if samples:
            dest = new["command"]["end_xy_m"]
            progress = math.dist(dest, following["xy"]) - math.dist(dest, samples[-1]["xy"])
        during = begin <= following["wall_ms"] < end
        continuous = False
        if samples:
            import numpy as np
            with np.load(root / "fresh_third_person_trace.npz", allow_pickle=False) as data:
                # Phase labels change as soon as the next gait is selected, before the next physics step.
                phases = data["phases"][event["tick"]:samples[-1]["tick"]+2]
                continuous = (len(phases) == samples[-1]["tick"] - event["tick"] + 2
                              and len(phases) > 1 and phases[0] == "base " + old["command"]["gait"]
                              and all(x == "base " + new["command"]["gait"] for x in phases[1:]))
        row.update(dispatch_during_inference=during, ms_before_reply=end-following["wall_ms"],
                   dispatch_delay_ms=following["wall_ms"]-event["wall_ms"],
                   measured_before_reply_m=travel, continuous_gait=continuous,
                   command_progress_before_reply_m=progress,
                   dispatch_after_call_start_ms=following["wall_ms"]-begin,
                   adapted_during_inference=bool(during and row["same_tick"] and row["changed_command"]
                                                 and row["goal_change_m"] > .10 and continuous and progress > .05))
    return updates


def redirect_timing(motion, tick, result):
    """Attribute only measured wall-clock misses, never infer a bad decision from expiry."""
    expiry = next((row for row in motion if row["event"] == "redirect_expired"
                   and row.get("request_tick") == tick), None)
    if expiry is None:
        return None
    delta = result["end"] - expiry["wall_ms"]
    return dict(component="coding_agent", operation="codex exec", model=result["model"],
                request_tick=tick, expiry_tick=expiry["tick"], latency_ms=result["end"]-result["begin"],
                reply_minus_expiry_ms=delta, status="late_reply" if delta > 0 else "expired_cause_unknown")


def audit(root):
    protocol = read(root / "protocol.json")
    meta = read(root / "fresh_meta.json")
    require((meta["task"], meta["seed"]) == (protocol["task"], protocol["seed"]), "different trial")
    video = decode(root / "fresh_clean.mp4")
    require(int(video["nb_read_frames"]) == meta["frames"], "incomplete video")
    calls = lines(root / "decisions.jsonl")
    motion = lines(root / "motion.jsonl")
    require(all(c["episode"] == protocol["episode"] for c in calls), "mixed episode")
    require("habit" not in protocol["devices"] and not (root / ".kinex/devices/habit").exists()
            and not (root / ".kinex/habit").exists() and not (root / ".kinex/belief/priors.json").exists(),
            "prior or habit evidence found")
    dispatches = base_dispatches(calls, motion)
    turns, changes = [], []
    committed = {c["request"]["proposal"] for c in calls if c["request"]["stage"] == "accept_redirect"
                 and c["result"].get("allowed")}
    previous = []
    # The inference socket can finish after a newer foreground decision.
    decisions = [c for c in calls if c["request"]["stage"] == "decide" and c["result"].get("input")]
    for call in sorted(decisions, key=lambda c: c["result"]["begin"]):
        req, result = call["request"], call["result"]
        provided = result["input"]["observations"]
        obs = req["observation"]
        require(provided == previous + [obs], "observation sequence mismatch")
        require(result["model"] == protocol["model"], "model changed")
        # Late or rejected previews never enter the episode belief history.
        if not obs["walk_in_flight"] or result["begin"] in committed:
            previous = provided
        decision = result["decision"]
        turns.append(dict(tick=obs["tick"], observations=len(provided), action=decision["remaining_subgoals"][0],
                          pad=decision["pad_revision"], moving=obs["walk_in_flight"],
                          latency_ms=result["end"]-result["begin"], allowed=result["allowed"],
                          evidence=decision["evidence"]))
        if not obs["walk_in_flight"]:
            continue
        samples = [row for row in motion if row["event"] == "walk_sample" and
                   result["begin"] <= row["wall_ms"] <= result["end"]]
        distance = math.dist(samples[0]["xy"], samples[-1]["xy"]) if len(samples) > 1 else 0.
        update = next((row for row in motion if row["event"] == "walk_update" and
                       (row.get("proposal") == result["begin"] if "proposal" in row else
                        row["graph_revision"] == result.get("graph_revision"))), None)
        after = [row for row in motion if update and row["event"] == "walk_sample"
                 and row["tick"] > update["tick"] and row["revision"] == update["revision"]
                 and row["goal"] == update["goal"]]
        motion_after = math.dist(after[-1]["xy"], update["xy"]) if after else 0.
        revised = bool(result["allowed"] and decision["remaining_subgoals"][0] == "approach"
                       and decision["pad_revision"] != obs["selected_pad"] and update
                       and update["revision"] == decision["pad_revision"] and update["change_m"] > .10)
        # Ignore stationary holds and tiny odometry jitter. Require steering ticks on the new command.
        proof = handoff(root, motion, dispatches, obs, result, update) if revised else None
        applied = bool(proof and proof["continuous"] and distance > .05 and motion_after > .05)
        changes.append(dict(timing=redirect_timing(motion, obs["tick"], result),
                            old_pad=obs["selected_pad"], selected_pad=decision["pad_revision"],
                            samples_during_inference=len(samples), travel_during_inference_m=distance,
                            update=update, subsequent_walk_samples=len(after), subsequent_travel_m=motion_after,
                            revised=revised, handoff=proof, applied_while_moving=applied))
    judge = meta["measures"]
    timings = {}
    if turns:
        latencies = [turn["latency_ms"] for turn in turns]
        timings = dict(min_ms=min(latencies), median_ms=median(latencies), max_ms=max(latencies))
    # Reconstruct the decision window from onboard detections and command clocks.
    # Include a suppressed trigger even if there was no asynchronous model call.
    windows = []
    for i, start in enumerate(motion):
        if start["event"] != "walk_command":
            continue
        initial = next(row for row in motion[:i] if row["event"] == "observed_pad"
                       and row["revision"] == start["revision"])
        end = next((j for j in range(i + 1, len(motion)) if motion[j]["event"] == "walk_end"), None)
        if end is None:
            continue
        changed = [row for row in motion[i+1:end] if row["event"] == "observed_pad"]
        if not changed:
            continue
        first = changed[0]
        windows.append(dict(start_revision=start["revision"], first_detection_tick=first["tick"],
                            changed_revisions=[row["revision"] for row in changed],
                            displacement_m=math.dist(first["centre_m"][:2], initial["centre_m"][:2]),
                            successive_distances_m=[math.dist(a["centre_m"], b["centre_m"])
                                                    for a, b in zip(changed, changed[1:])],
                            consensus_tolerance_m=.055, stop_tick=motion[end]["tick"],
                            ticks_left=motion[end]["tick"] - first["tick"],
                            wall_ms_left=motion[end]["wall_ms"] - first["wall_ms"],
                            requested=any(row["event"] == "request_while_walking" for row in motion[i+1:end])))
    local = local_updates(root, calls, motion, dispatches)
    visual = [c for c in calls if c["request"]["stage"] == "visual"]
    queries = [c for c in visual if c["request"].get("prompt")]
    checks = [m for m in motion if m["event"] == "release_check"]
    if protocol.get("grounding") == "sam3_rgbd":
        require("sam3" in protocol["devices"], "no SAM 3 device")
        if judge["passed"]:
            require({c["request"]["entity"] for c in queries} == {"payload", "destination"},
                    "missing semantic acquisition")
            require(checks and checks[-1]["allowed"], "missing release evidence")
    return dict(local_updates=local, local_adaptation_during_inference=any(
                    row["adapted_during_inference"] for row in local),
                grounding=protocol.get("grounding", "palette"), semantic_queries=len(queries),
                rgbd_updates=len(visual)-len(queries), release_checks=checks,
                distractor_max_displacement_m=judge.get("distractor_max_displacement_m"),
                drift_1s_m=judge.get("drift_1s_m"), upright_cos=judge.get("upright_cos"),
                holds=[m for m in motion if m["event"] in ("hold", "track_lost")],
                model=protocol["model"], task=meta["task"], seed=meta["seed"],
                base_dispatches=dispatches,
                habit_execution="disabled", prior_store="empty", decisions=turns, revisions=changes,
                model_latency=timings, in_motion_windows=windows,
                agent_replanned_in_motion=any(row["applied_while_moving"] for row in changes),
                judge=judge["passed"], falls=judge["falls"], error_m=judge.get("target_error_m"),
                lifted=judge.get("lifted"), placed=judge.get("placed_on_target"), steps=meta["steps"],
                sim_s=meta["sim_time_s"], video=video, grasp_checks=[c["result"].get("allowed") for c in calls
                if c["request"]["stage"] == "observe"], errors=[m for m in motion if m["event"] == "error"],
                command=[m for m in motion if m["event"] == "place_command"])


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    result = audit(folder)
    (folder / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
