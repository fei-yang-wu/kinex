"""Guard the doorway before sending a goal. A clearance probe never commands motion."""
import asyncio

import numpy as np
from kinex import args, device, finish
from kinex.lib.belief import read_episode, read_priors
from kinex.lib.habit import InnovationMonitor, clearance_radius, read_registry, run_guarded


async def main():
    habit, = [h for h in read_registry()["habits"] if h["id"] == "halo-door"]
    if habit["status"] not in ("candidate", "active"):
        raise ValueError("door traversal is demoted")
    prior, = [p for p in read_priors(domain=habit["domain"])["priors"]
              if p["id"] == habit["guards"][0]["prior_id"]]
    model = prior["prior_data"]
    doorway, = [b["value"] for b in read_episode()["beliefs"] if b["key"] == "door.geometry"]
    probe = "probe_clearance_m" in args()
    gap = args().get("probe_clearance_m", doorway["gap_m"])
    observed = np.array([*doorway["hinge_m"][:2], gap])
    monitor = InnovationMonitor(np.zeros(3), model["covariance_m2"], clearance_radius(gap))

    def check(measurement):
        return monitor.check(np.asarray(measurement) - model["mean_m"])

    guard = run_guarded(lambda _: (True, observed.tolist()), check, max_steps=1)
    if probe or guard["status"] == "surprise":
        finish(guard)
        return

    g1 = device("g1")
    scene = await g1.service("scene_state")()
    if (scene["layout"]["door"]["open_deg"] != doorway["open_deg"]
            or not np.allclose(scene["objects"]["door"]["position_m"], doorway["hinge_m"])):
        raise ValueError("door geometry changed since observation")
    goal = g1.action("execute_skill")(skill=model["skill"])
    await goal
    finish({"guard": guard, "status": goal.status, "version": habit["version"]})


asyncio.run(main())
