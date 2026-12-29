"""Check both visual landmarks before either half of a box transfer."""
import asyncio
import numpy as np

from kinex import args, finish, world
from kinex.lib.belief import read_episode, read_priors
from kinex.lib.habit import InnovationMonitor, clearance_radius, read_registry, run_guarded
from guarded import execute


async def main():
    request = args()
    name = request["subtask"]
    if name not in ("pick_box", "place_box"):
        raise ValueError(name)
    habit_id = request.get("habit_id", "halo-box-pick-place")
    habit, = [h for h in read_registry()["habits"] if h["id"] == habit_id]
    if habit["status"] not in ("candidate", "active"):
        raise ValueError(f"{habit_id} demoted")
    priors = read_priors(domain=habit["domain"])["priors"]
    model, = [p["prior_data"] for p in priors if p["id"] == "box-pick-place" and p["status"] == "active"]
    beliefs = {b["key"]: b["value"] for b in read_episode()["beliefs"]}
    box, pad = beliefs["box.pick"], beliefs["target.place"]
    xyz, target = box["box_xyz"], pad["target_xyz"]
    measured = [xyz[2], target[2], box["robot_dist_m"], pad["robot_dist_m"]]
    delta = np.asarray(measured) - model["mean"]
    covariance = np.asarray(model["covariance"])
    tau = clearance_radius(np.linalg.norm(np.subtract(xyz[:2], target[:2])))
    monitor = InnovationMonitor(np.zeros_like(delta), covariance, tau)
    guard = run_guarded(lambda _: (True, delta.tolist()), monitor.check, max_steps=1)
    guard.update(m2=float(delta @ np.linalg.solve(covariance, delta)), tau2=tau*tau, measured=measured)
    if guard["status"] == "surprise":
        result = dict(status="surprise", stage_result=None, time_s=(await world.now()).time_s)
    elif name == "pick_box":
        result = await execute(name, None, box_xyz=xyz)
    else:
        result = await execute(name, bool(request.get("finish", False)),
                               local=bool(request.get("local", False)), target_xyz=target)
    finish(dict(**result, version=habit["version"], guard=guard))


asyncio.run(main())
