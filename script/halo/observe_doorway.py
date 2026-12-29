"""Measure the HALO doorway and approach pose without advancing the world."""
import asyncio
import math

import numpy as np
from kinex import device, finish, world
from kinex.lib.belief import BeliefGraph, ObjectBelief


async def main():
    g1 = device("g1")
    robot = await g1.service("robot_state")()
    scene = await g1.service("scene_state")()
    stamp = (await world.now()).time_s
    assert scene["skill"] == "door" and stamp == scene["time_s"] == robot["time_s"] == 0
    angle = math.radians(scene["layout"]["door"]["open_deg"])
    yaw = -math.pi / 2 - angle
    expected = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    graph = BeliefGraph()
    # HALO's fixed hinge and the layout yaw provide a geometric prediction.
    graph.add(ObjectBelief("door", [4.6, 1.95, 0.], np.eye(3) * .01, orn_quat=expected))
    graph.add(ObjectBelief("pelvis", [0., 0., 0.], np.eye(3) * 100, orientation_var=100))
    for key, pose in (("door", scene["objects"]["door"]), ("pelvis", robot["pelvis"])):
        q = pose["orientation_xyzw"]
        assert len(q) == 4 and np.isclose(np.linalg.norm(q), 1., atol=1e-6, rtol=0)
        if key == "door":
            # A norm check alone cannot distinguish xyzw from wxyz.
            assert math.isclose(abs(np.dot(q, expected)), 1., abs_tol=1e-6)
        fused = graph.observe_visual(key, pose["position_m"], np.eye(3) * 1e-6, stamp,
                                     orn_quat=q, orn_var=1e-6)
        assert fused
        assert np.isclose(np.linalg.norm(graph[key].orn_quat), 1.)
    door = graph["door"]
    # Perpendicular distance from the far jamb to the leaf, as in door_shuffle.door_line.
    normal = np.array([-math.cos(angle), math.sin(angle)])
    gap = ([4.65, 2.85] - door.pos_mean[:2]) @ normal
    finish({"hinge_m": door.pos_mean, "orientation_xyzw": door.orn_quat,
            "open_deg": scene["layout"]["door"]["open_deg"], "gap_m": gap,
            "start_m": graph["pelvis"].pos_mean, "pelvis_xyzw": graph["pelvis"].orn_quat,
            "stamp_s": stamp})


asyncio.run(main())
