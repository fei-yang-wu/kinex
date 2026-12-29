"""Check both visual landmarks before either half of a five-finger transfer.

The object and pad positions come only from the episode's RGB-D beliefs.
`probe_xyz` replaces the object position in the guard and never moves the robot.

A pick that ends with GRASP_INSUFFICIENT_CONTACTS is a surprise of the
contact innovation monitor. The habit diagnoses the stall side from the
tactile snapshot, re-observes the object with onboard RGB-D, re-checks the
refreshed geometry against the prior and re-aims, at most RETRIES times.
`perturb_lateral_m` shifts the first aim to the robot's right of the
approach bearing; it exists to demonstrate the reflex.
"""
import asyncio

import numpy as np

from kinex import args, device, finish, world
from kinex.lib.belief import read_episode, read_priors
from kinex.lib.habit import InnovationMonitor, clearance_radius, read_registry, run_guarded
from guarded import execute
from tactile import contact_guard, diagnose

PRIOR = "dex-grasp"
RETRIES = 2
SHIFT_SD_M = .02   # a brushed object may shift this much and still be re-aimed


def geometry_guard(model, xyz, target, distance, target_distance):
    measured = [xyz[2], target[2], distance, target_distance]
    delta = np.asarray(measured) - model["mean"]
    covariance = np.asarray(model["covariance"])
    tau = clearance_radius(np.linalg.norm(np.subtract(xyz[:2], target[:2])))
    monitor = InnovationMonitor(np.zeros_like(delta), covariance, tau)
    guard = run_guarded(lambda _: (True, delta.tolist()), monitor.check, max_steps=1)
    guard.update(m2=float(delta @ np.linalg.solve(covariance, delta)), tau2=tau*tau, measured=measured)
    return guard


async def pelvis():
    return np.asarray((await device("g1").service("robot_state")())["pelvis"]["position_m"])


async def reobserve():
    """The object alone, from both cameras. The pad has not moved, and beside
    the stand it is out of view; its belief stays."""
    from observe_dex_rgbd import DEX
    from observe_rgbd import acquire
    return await acquire("dex", DEX[:1])


def displacement(before, after):
    """Did the missed grasp move the object? Residual between the refreshed
    and the previous estimate, against both covariances and SHIFT_SD_M."""
    residual = np.subtract(after["obj_xyz"], before["obj_xyz"])
    covariance = np.diag(np.add(before["cov_diag"], after["cov_diag"]) + SHIFT_SD_M**2)
    monitor = InnovationMonitor(np.zeros(3), covariance, 3.)
    guard = run_guarded(lambda _: (True, residual.tolist()), monitor.check, max_steps=1)
    guard.update(m2=float(residual @ np.linalg.solve(covariance, residual)), tau2=9., measured=residual.tolist())
    return guard


async def pick(request, model, obj, pad, guard):
    xyz, target, distance = list(obj["obj_xyz"]), pad["target_xyz"], obj["robot_dist_m"]
    attempts, refreshed = [], None
    for index in range(1 + RETRIES):
        aim = np.asarray(xyz, float)
        shift = float(request.get("perturb_lateral_m", 0.)) if index == 0 else 0.
        if shift:
            bearing = aim[:2] - (await pelvis())[:2]
            bearing /= np.linalg.norm(bearing)
            aim[:2] += shift * np.array([bearing[1], -bearing[0]])
        result = await execute("dex_pick", None, obj_xyz=aim.tolist())
        stage = result["stage_result"] or {}
        record = dict(attempt=index + 1, aim_xyz=aim.tolist(), perturb_lateral_m=shift, status=result["status"],
                      grasp_event=stage.get("grasp_event"), start_s=result["start_s"],
                      start_wall_ms=result["start_wall_ms"], time_s=result["time_s"])
        attempts.append(record)
        snapshot = stage.get("tactile")
        if snapshot is None:
            break
        record["contact_guard"] = contact = contact_guard(snapshot)
        if contact["status"] != "surprise":
            break
        # The fingers closed without an opposed, blocked grasp: log and diagnose.
        record["surprise"] = contact["surprise"]
        record["diagnostic"] = diagnose(snapshot)
        if index == RETRIES:
            break
        seen = await reobserve()
        if seen.get("missing"):
            record["reobserve"] = {"missing": seen["missing"], "time_s": seen["time_s"]}
            break
        # The guards range from the first observation's stance; keep that range.
        fresh = {**seen["derived_beliefs"]["dex.pick"], "robot_dist_m": distance,
                 "reobserved_dist_m": seen["derived_beliefs"]["dex.pick"]["robot_dist_m"]}
        moved = displacement(obj, fresh)
        # Heights are re-measured; the planar ranges stay those of the first
        # observation, since the robot has since walked up to the stand.
        guard = geometry_guard(model, fresh["obj_xyz"], target, distance, pad["robot_dist_m"])
        obj = {**obj, **fresh}
        xyz = list(obj["obj_xyz"])
        refreshed = dict(derived_beliefs={"dex.pick": obj}, perception_stats=seen["perception_stats"],
                         belief_graph_summary=seen["belief_graph_summary"], time_s=seen["time_s"])
        record.update(event="TACTILE_REAIM", reobserve=refreshed, guard=guard, displacement_guard=moved)
        if guard["status"] == "surprise" or moved["status"] == "surprise":
            guard = guard if guard["status"] == "surprise" else moved
            break
    last = attempts[-1]
    if last.get("contact_guard", {}).get("status") == "surprise" or guard["status"] == "surprise":
        # Retries exhausted, no view, or refreshed geometry outside the tube: abort.
        result = {**result, "status": "surprise"}
    return dict(**result, guard=guard, attempts=attempts, refreshed=refreshed,
                contact_guard=last.get("contact_guard"))


async def main():
    request = args()
    name = request["subtask"]
    if name not in ("dex_pick", "dex_place"):
        raise ValueError(name)
    habit_id = request.get("habit_id", "halo-dex-pick-place")
    habit, = [h for h in read_registry()["habits"] if h["id"] == habit_id]
    if habit["status"] not in ("candidate", "active"):
        raise ValueError(f"{habit_id} demoted")
    priors = read_priors(domain=habit["domain"])["priors"]
    model, = [p["prior_data"] for p in priors if p["id"] == PRIOR and p["status"] == "active"]
    beliefs = {b["key"]: b["value"] for b in read_episode()["beliefs"]}
    obj, pad = beliefs["dex.pick"], beliefs["target.place"]
    xyz, target = obj["obj_xyz"], pad["target_xyz"]
    distance = obj["robot_dist_m"]
    probe = request.get("probe_xyz")
    if probe is not None:
        # A hypothetical object position, ranged from the measured pelvis.
        xyz, distance = list(probe), float(np.linalg.norm(np.subtract(probe[:2], (await pelvis())[:2])))
    guard = geometry_guard(model, xyz, target, distance, pad["robot_dist_m"])
    if probe is not None or guard["status"] == "surprise":
        result = dict(status="surprise" if guard["status"] == "surprise" else "probe", stage_result=None,
                      probe=probe is not None, time_s=(await world.now()).time_s, guard=guard)
    elif name == "dex_pick":
        result = await pick(request, model, obj, pad, guard)
    else:
        result = dict(**await execute(name, bool(request.get("finish", False)),
                                      local=bool(request.get("local", False)), target_xyz=list(target)), guard=guard)
    finish(dict(**result, version=habit["version"]))


asyncio.run(main())
