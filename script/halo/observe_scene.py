"""Fuse privileged HALO poses in world metres, with ROS xyzw orientations."""
import asyncio
import math

import numpy as np
from kinex import args, device, finish, world
from kinex.lib.belief import BeliefGraph, ObjectBelief


def derive(objects, layout, pelvis):
    beliefs = {}
    for key, obj in objects.items():
        pos, q = obj["position_m"], obj["orientation_xyzw"]
        spec = layout[key]
        dist = np.linalg.norm(pos[:2] - pelvis[:2])
        yaw = spec.get("yaw", 0.)
        angle = math.degrees(yaw)
        if key == "door":
            opening = math.radians(spec["open_deg"])
            normal = [-math.cos(opening), math.sin(opening)]
            gap = np.dot([4.65, 2.85] - pos[:2], normal)
            beliefs["door.geometry"] = dict(hinge_m=pos, orientation_xyzw=q, open_deg=spec["open_deg"], gap_m=gap)
        elif key == "chair":
            beliefs["chair.approach"] = dict(chair_m=pos, yaw_deg=angle, robot_dist_m=dist,
                                             front_vec=[math.sin(yaw), -math.cos(yaw)], orientation_xyzw=q)
        elif key == "box":
            x, y, z, w = q
            beliefs["box.push"] = dict(box_m=pos, orientation_xyzw=q, robot_dist_m=dist,
                                       yaw_deg=math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))))
        elif key == "table":
            under = "crawl_through" if spec["top"] < 1.05 else "crouch_under"
            beliefs["table.clearance"] = dict(table_m=pos, top_m=spec["top"], size_m=spec["size"],
                                              yaw_deg=angle, recommended_subtask=under)
        elif key == "human":
            beliefs["human.target"] = dict(human_m=pos, yaw_deg=angle, robot_dist_m=dist)
    return beliefs


async def main():
    g1 = device("g1")
    robot = await g1.service("robot_state")()
    scene = await g1.service("scene_state")()
    stamp = (await world.now()).time_s
    if (args() or {}).get("door_only"):
        scene = {**scene, "objects": {"door": scene["objects"]["door"]},
                 "layout": {"door": scene["layout"]["door"]}}
    graph, summary, poses = BeliefGraph(), [], {}
    for key, pose in {"pelvis": robot["pelvis"], **scene["objects"]}.items():
        xyz, q = pose["position_m"], pose["orientation_xyzw"]
        assert len(q) == 4 and abs(np.linalg.norm(q) - 1.) < 1e-6
        graph.add(ObjectBelief(key, xyz, np.eye(3), orn_quat=q))
        sample_t = robot["time_s"] if key == "pelvis" else scene["time_s"]
        fused = graph.observe_visual(key, xyz, np.eye(3) * 1e-6, sample_t, orn_quat=q, orn_var=1e-6)
        node = graph[key]
        diag = np.diag(node.pos_cov_3x3)
        assert fused and np.isfinite(diag).all() and (diag > 0).all()
        summary.append(dict(key=key, pos_mean=node.pos_mean, pos_cov_diag=diag, orn_quat_xyzw=node.orn_quat))
        poses[key] = dict(position_m=node.pos_mean, orientation_xyzw=node.orn_quat)
    pelvis = poses.pop("pelvis")
    finish(dict(time_s=stamp, skill=scene["skill"], pelvis=pelvis, objects=poses,
                derived_beliefs=derive(poses, scene["layout"], pelvis["position_m"]),
                contacts_N=robot["contacts_N"], belief_graph_summary=summary))


asyncio.run(main())
