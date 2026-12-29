"""Acquire aligned RGB-D and fuse world landmarks using only onboard sensors.

Run directly for the box transfer. `observe_dex_rgbd.py` reuses `acquire` for
the dexterous object.
"""
import asyncio
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from kinex import args, device, finish, world
from kinex.lib.belief import BeliefGraph, ObjectBelief
from kinex.lib.images import camera_frame, camera_geometry, image_array
from rgbd import COLORS, annotate, components, estimate

# (colour landmark, episode belief, position field, pixel-count label)
BOX = (("carry_box", "box.pick", "box_xyz", "box"), ("target_pad", "target.place", "target_xyz", "target"))


async def observe(name, geometry, mode):
    image, depth = await camera_frame(name)
    state = await device("g1").service("robot_state")()
    pose = state["cameras"][name]
    eye = np.asarray(pose["position_m"])
    q = pose["orientation_xyzw"]
    assert abs(np.linalg.norm(q) - 1) < 1e-6
    rotation = Rotation.from_quat(q)
    t = image.header.stamp.sec + image.header.stamp.nanosec * 1e-9
    rgb = image_array(image).copy()
    z = image_array(depth) * .001
    measurements = {}
    for key, rect, mask in components(rgb, mode):
        x, y, w, h = rect
        v, u = np.where(mask & (z > 0) & np.isfinite(z))
        if len(u) < 40:
            continue
        # A truncated silhouette can move the estimated centre by a half-width.
        if x == 0 or y == 0 or x+w == rgb.shape[1] or y+h == rgb.shape[0]:
            continue
        count = len(u)
        if count > 2000:
            idx = np.linspace(0, count-1, 2000, dtype=int)
            u, v = u[idx], v[idx]
        rays = await geometry.unproject(np.column_stack((u, v)), stream="color")
        cloud = rotation.apply(rays*z[v, u, None]) + eye
        fit = estimate(key, cloud, eye)
        if fit is None:
            continue
        measurements[key] = (*fit, count)
        annotate(rgb, key, rect)
    return t, name, state, rgb, measurements


async def acquire(mode, landmarks):
    """Three paired head and chest acquisitions fused into one BeliefGraph."""
    names = ("camera_head", "camera_chest")
    geometry = {cam: await camera_geometry(cam) for cam in names}
    graph = BeliefGraph()
    counts = {key: 0 for key, *_ in landmarks}
    used, frames, traces = set(), [], []
    for index in range(3):
        if index:
            await asyncio.sleep(.08)
        views = await asyncio.gather(*(observe(cam, geometry[cam], mode) for cam in names))
        for stamp, name, state, rgb, observations in sorted(views):
            if name == "camera_head":
                preview, pelvis = rgb, state["pelvis"]
            for key, (xyz, cov, count) in observations.items():
                if key not in counts:
                    continue
                if key not in graph.objects:
                    graph.add(ObjectBelief(key, xyz, np.eye(3)))
                node = graph[key]
                # Two cameras may expose at exactly the same simulator tick.
                if stamp < node.last_seen_t - 1e-6:
                    continue
                t = max(stamp, np.nextafter(node.last_seen_t, np.inf))
                assert graph.observe_visual(key, xyz, cov, t)
                counts[key] += count
                used.add(name)
            frames.append(dict(camera=name, stamp_s=stamp, fk_s=state["time_s"],
                               pixels={k: row[2] for k, row in observations.items()}))
        traces.append(sum(np.trace(n.pos_cov_3x3) for n in graph.objects.values()))
        if index == 0 and not all(counts.values()):
            return dict(time_s=(await world.now()).time_s, pelvis=pelvis,
                        missing=[key for key, count in counts.items() if not count], views=frames)

    derived, summary = {}, []
    for i, (key, belief, field, _) in enumerate(landmarks):
        node = graph[key]
        diag = np.diag(node.pos_cov_3x3)
        xyz = node.pos_mean
        distance = np.linalg.norm(xyz[:2] - pelvis["position_m"][:2])
        derived[belief] = {field: xyz, "robot_dist_m": distance, "cov_diag": diag}
        summary.append(dict(key=key, pos_mean=xyz, pos_cov_diag=diag))
        label = f"{key}  " + " ".join(f"{x:.3f}" for x in xyz) + f" m  +/- {np.sqrt(diag.mean())*1000:.1f} mm"
        cv2.rectangle(preview, (0, 345+27*i), (639, 371+27*i), (10, 20, 30), -1)
        cv2.putText(preview, label, (10, 365+27*i), cv2.FONT_HERSHEY_SIMPLEX, .54, COLORS[key], 1, cv2.LINE_AA)
    out = args().get("out_png")
    if out and not cv2.imwrite(str(Path(out)), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
        raise IOError(out)
    stats = dict(frames=3, cameras_used=sorted(used), views=frames,
                 **{label + "_pixels": counts[key] for key, _, _, label in landmarks},
                 cov_trace_before=traces[0], cov_trace_after=traces[-1], out_png=out)
    return dict(time_s=(await world.now()).time_s, pelvis=pelvis, derived_beliefs=derived,
                belief_graph_summary=summary, perception_stats=stats)


if __name__ == "__main__":
    finish(asyncio.run(acquire("box", BOX)))
