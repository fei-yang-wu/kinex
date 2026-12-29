"""Check a transferred geometry prior before sending one HALO stage."""
import time

import numpy as np
from kinex import RPCError, args, device, finish, world
from kinex.lib.belief import read_episode, read_priors
from kinex.lib.habit import InnovationMonitor, Surprise, clearance_radius, read_registry, run_guarded


async def execute(subtask, final, **params):
    start = (await world.now()).time_s
    wall = time.time_ns() // 1_000_000
    if final is not None:
        params["finish"] = final
    goal = device("g1").action("execute_skill")(subtask=subtask, **params)
    try:
        await goal
    except RPCError:
        if goal.status != "aborted":
            raise
    return dict(status=goal.status, stage_result=goal.result, time_s=(await world.now()).time_s,
                start_s=start, start_wall_ms=wall)


async def guarded(default_id, subtask, key, position, vector):
    request = args()
    habit_id = request.get("habit_id", default_id)
    habit, = [h for h in read_registry()["habits"] if h["id"] == habit_id]
    if habit["status"] not in ("active", "candidate"):
        raise ValueError(f"{habit_id} demoted")
    descriptor, = habit["guards"]
    prior, = [p for p in read_priors(domain=habit["domain"])["priors"] if p["id"] == descriptor["prior_id"]]
    model = prior["prior_data"]
    if model["subtask"] != subtask or descriptor["key"] != key:
        raise ValueError("mismatched habit and observation")
    belief, = [b["value"] for b in read_episode()["beliefs"] if b["key"] == key]
    scene = await device("g1").service("scene_state")()
    obj = key.split(".")[0]
    pose = scene["objects"][obj]
    current = np.array(pose["position_m"])
    distance = np.linalg.norm(current[:2] - scene["pelvis"]["position_m"][:2])
    measured, clearance = vector(belief, current, distance)
    delta = np.asarray(measured) - model["mean"]
    covariance = np.asarray(model["covariance"])
    tau = clearance_radius(clearance)
    monitor = InnovationMonitor(np.zeros_like(delta), covariance, tau)

    def check(value):
        if (np.linalg.norm(current - belief[position]) > .015
                or abs(np.dot(pose["orientation_xyzw"], belief["orientation_xyzw"])) < .9999
                or (obj == "door" and scene["layout"]["door"]["open_deg"] != belief["open_deg"])):
            return Surprise("geometry_changed")
        return monitor.check(value)

    guard = run_guarded(lambda _: (True, delta.tolist()), check, max_steps=1)
    guard.update(m2=float(delta @ np.linalg.solve(covariance, delta)), tau2=tau*tau,
                 measured=measured, time_s=scene["time_s"])
    if guard["status"] == "surprise":
        finish(dict(status="surprise", guard=guard, version=habit["version"], stage_result=None,
                    time_s=scene["time_s"]))
        return
    result = await execute(subtask, bool(request.get("finish", False)))
    finish(dict(**result, version=habit["version"], guard=guard))
