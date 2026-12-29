"""Track a planar patch from a semantic mask and registered, world-frame surface samples."""
from pathlib import Path

import cv2
import numpy as np

from .state import require


def frame_data(root, capture, tick):
    """Read one acquisition. An ID cannot be a path outside this episode."""
    base = Path(root) / "onboard"
    require(isinstance(capture, str) and capture.isdecimal(), "invalid capture id")
    path = base / capture
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        require(int(data["tick"]) == tick, "capture time mismatch")
        rgb = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_COLOR)
        require(rgb is not None and rgb.shape[:2] == data["depth_m"].shape, "unregistered RGB-D")
        return rgb[:, :, ::-1], data["surface_uv"], data["surface_xyz"]


def surface(rgb, uv, xyz, masks, prior):
    """Use a mask for identity. Between detections, match its measured chromaticity on the support."""
    if len(uv) < 24:
        return {"status": "missing"}
    u, v = uv.T
    colors = rgb[v, u].astype(np.float32)
    colors /= np.maximum(colors.sum(axis=1, keepdims=True), 1)
    if masks is None:
        if prior is None:
            return {"status": "unbound"}
        seeds = [(prior["appearance"], None)]
    else:
        seeds = []
        for mask in masks:
            require(mask is not None and mask.shape == rgb.shape[:2], "unaligned segmentation")
            member = mask[v, u] > 0
            if member.sum() >= 24:
                seeds.append((np.median(colors[member], axis=0), member))
    candidates = []
    for color, member in seeds:
        # Retain the original appearance through occlusion, without learning background pixels.
        if prior and np.linalg.norm(np.asarray(color) - prior["appearance"]) > .10:
            continue
        match = np.linalg.norm(colors - color, axis=1) < .070
        if prior:
            delta = xyz - prior["centre"]
            match &= (np.abs(delta[:, 2]) < .055) & (np.linalg.norm(delta[:, :2], axis=1) < .70)
        image = np.zeros(rgb.shape[:2], np.uint8)
        image[v[match], u[match]] = 1
        n, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
        ids = labels[v, u]
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 24:
                continue
            x, y, w, h = stats[i, :4]
            if min(x, y) <= 0 or x+w >= image.shape[1] or y+h >= image.shape[0]:
                continue
            chosen = ids == i
            if member is not None and (chosen & member).sum() < .45 * max(member.sum(), chosen.sum()):
                continue
            points = xyz[chosen]
            lo, hi = np.percentile(points, [3, 97], axis=0)
            if hi[2]-lo[2] > .025 or not np.isfinite(points).all():
                continue
            size = hi[:2] - lo[:2]
            if min(size) < .015:
                continue
            if prior:
                ratio = size / prior["size_m"]
                if min(ratio) < .60 or max(ratio) > 1.60:
                    continue
            centre = (lo+hi) / 2
            centre[2] = np.median(points[:, 2])
            if any(np.linalg.norm(centre - c["centre"]) < .01 for c in candidates):
                continue
            candidates.append(dict(centre=centre.tolist(), size_m=size.tolist(), pixels=int(len(points)),
                                   appearance=list(map(float, color)), surface_spread_m=float(hi[2]-lo[2])))
    if len(candidates) != 1:
        return {"status": "ambiguous" if candidates else "missing"}
    return {"status": "observed", **candidates[0]}


def read_masks(paths, size):
    if paths is None:
        return None
    masks = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    require(all(m is not None and m.shape == size for m in masks), "unaligned segmentation")
    return masks
