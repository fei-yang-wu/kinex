"""Normalised [0..1000] 2D points and boxes -> 3D world estimates with covariance -> BeliefGraph.

Convention (Gemini/robotics-ER style): a box is [ymin, xmin, ymax, xmax] and a
point is [y, x], each coordinate in [0, 1000] across the image. Coordinate
n maps to the continuous image coordinate n / 1000 * size, and the pixel
index coordinate is that minus 0.5 (pixel u covers [u, u + 1)).

Back-projection uses only onboard signals: the registered metric depth Z, the
pinhole intrinsics and the optical camera pose from forward kinematics
(sensors.RGBDFrame). For a pixel (u, v) at depth Z

    p_cam = [(u + o - cx) Z / fx, (v + o - cy) Z / fy, Z],  p_world = R p_cam + t.

First-order covariance: with J = d p_cam / d(u, v, Z) =
[[Z/fx, 0, x/Z], [0, Z/fy, y/Z], [0, 0, 1]],

    Sigma_world = R J diag(s_u^2, s_v^2, s_Z^2) J^T R^T + Sigma_extrinsic,

where s_u, s_v is the grounder's localisation error in pixels, s_Z the depth
noise (s_Z = a + b Z^2) and Sigma_extrinsic a floor for FK and calibration
error. A box uses its foreground surface points: their mean, the sample
covariance divided by the count, plus the same model for the box centre.
These are model uncertainties: they omit correlated calibration bias.

Grounders (async ground(frame, query) -> [Detection]):

  OfflineGrounder  deterministic, no keys: hue segmentation calibrated to the
                   kinex-sim palette after the AgX display transform. CI and
                   repeatable evaluations use it.
  VLMGrounder      HTTP adapter for Gemini (generateContent), OpenAI-compatible
                   chat completions or Ollama, plus the local Codex CLI adapter
                   (provider='codex', e.g. gpt-6.3-astra with low reasoning effort).
                   Chosen by arguments or environment variables (AGENTIC_VLM_PROVIDER,
                   AGENTIC_VLM_MODEL, AGENTIC_VLM_EFFORT, AGENTIC_VLM_BASE_URL,
                   GEMINI_API_KEY | OPENAI_API_KEY, OLLAMA_HOST).
"""
import asyncio
import base64
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- normalised coordinates
SCALE = 1000.
SURFACE_VARIANCE_FLOOR = .008 ** 2


def normalized_to_pixel(y, x, K):
    """Pixel-index coordinates (u, v) of a normalised point."""
    return np.asarray(x, float) / SCALE * K.width - .5, np.asarray(y, float) / SCALE * K.height - .5


def pixel_to_normalized(u, v, K):
    return (np.asarray(v, float) + .5) / K.height * SCALE, (np.asarray(u, float) + .5) / K.width * SCALE


def check_box(box):
    b = np.asarray(box, float)
    if b.shape != (4,) or not np.isfinite(b).all() or (b < 0).any() or (b > SCALE).any() \
            or b[0] >= b[2] or b[1] >= b[3]:
        raise ValueError(f"expected [ymin, xmin, ymax, xmax] in [0, 1000] with min < max, got {box}")
    return b


def check_point(point):
    p = np.asarray(point, float)
    if p.shape != (2,) or not np.isfinite(p).all() or (p < 0).any() or (p > SCALE).any():
        raise ValueError(f"expected [y, x] in [0, 1000], got {point}")
    return p


@dataclass
class DepthModel:
    a_m: float = .002            # depth noise sigma = a + b Z^2
    b_per_m: float = .0025
    extrinsic_m: float = .005    # FK / calibration floor per axis

    def sigma(self, z):
        return self.a_m + self.b_per_m * z * z


def pixel_covariance(frame, u, v, z, sigma_px, depth_model):
    K = frame.K
    p = K.unproject(u, v, z)
    J = np.array([[z / K.fx, 0., p[0] / z], [0., z / K.fy, p[1] / z], [0., 0., 1.]])
    S = np.diag([sigma_px ** 2, sigma_px ** 2, depth_model.sigma(z) ** 2])
    R = frame.T_world_cam[:3, :3]
    cov = R @ J @ S @ J.T @ R.T + np.eye(3) * depth_model.extrinsic_m ** 2
    return (cov + cov.T) / 2


def _to_world(frame, p_cam):
    return frame.T_world_cam[:3, :3] @ p_cam + frame.T_world_cam[:3, 3]


def _bilinear_depth(depth, u, v, jump_m=.05, jump_rel=.03):
    """Depth at a sub-pixel location from its four neighbours (inverse-depth bilinear), or None across a depth edge or a hole."""
    h, w = depth.shape
    u0, v0 = int(np.floor(u)), int(np.floor(v))
    if u0 < 0 or v0 < 0 or u0 + 1 >= w or v0 + 1 >= h:
        return None
    q = depth[v0:v0 + 2, u0:u0 + 2].astype(float)
    if not (np.isfinite(q).all() and (q > .05).all()) or q.max() - q.min() > max(jump_m, jump_rel * q.min()):
        return None
    # Inverse depth is affine in the pixel coordinates over a plane, so interpolate 1 / Z.
    a, b = u - u0, v - v0
    r = 1. / q
    return float(1. / (r[0, 0] * (1 - a) * (1 - b) + r[0, 1] * a * (1 - b) + r[1, 0] * (1 - a) * b + r[1, 1] * a * b))


def backproject_point(frame, point, sigma_px=1.5, window=2, depth_model=None):
    """World xyz and covariance of a normalised [y, x] point: the median valid depth in a
    (2 window + 1)^2 neighbourhood. None when no depth is there."""
    depth_model = depth_model or DepthModel()
    y, x = check_point(point)
    u, v = normalized_to_pixel(y, x, frame.K)
    z = _bilinear_depth(frame.depth, u, v)
    if z is None:
        ui, vi = int(np.clip(np.rint(u), 0, frame.K.width - 1)), int(np.clip(np.rint(v), 0, frame.K.height - 1))
        patch = frame.depth[max(0, vi - window):vi + window + 1, max(0, ui - window):ui + window + 1]
        good = patch[np.isfinite(patch) & (patch > .05)]
        if not good.size:
            return None
        z = float(np.median(good))
    cov = pixel_covariance(frame, u, v, z, sigma_px, depth_model)
    return _to_world(frame, frame.K.unproject(u, v, z)), cov


def _support_plane(z, prior):
    """Rank height peaks, combining adjacent bins split by sensor noise."""
    bins = np.floor(z / .015).astype(int)
    levels, counts = np.unique(bins, return_counts=True)
    peaks = []
    for i in np.argsort(-counts):
        if peaks and counts[i] < min(.05 * len(z), 400):
            break
        if any(abs(levels[i] - level) <= 2 for level, _, _ in peaks):
            continue
        region = z[np.abs(bins - levels[i]) <= 1]
        peaks.append((levels[i], len(region), float(np.median(region))))

    def rank(peak):
        _, n, height = peak
        preferred = prior is not None and abs(height - prior) <= .05 and n >= min(.15 * len(z), 400)
        return preferred, n

    plane = max(peaks, key=rank)[2]
    return np.abs(z - plane) <= .025, len(peaks), float(np.mean(z > plane + .03))


def backproject_box(frame, box, mask=None, sigma_px=1.5, depth_model=None, inner=.8, band_m=.12,
                    min_points=6, along_ray_m=0., *, role: str = "solid_object",
                    surface_z_prior: float | None = None, return_info: bool = False, exclude_spheres=()):
    """World centre and covariance of the foreground surface inside a normalised box.

    Without a pixel mask the foreground is the depth band within ``band_m`` (or 12 % of the depth) behind
    the 20th depth percentile of the inner box. ``along_ray_m`` moves the visible-surface centre that far
    along the horizontal viewing ray, toward a solid object's axis. Support surfaces instead use
    world-height modes. Returns (xyz, cov, n) or None. return_info appends a diagnostics dict."""
    depth_model = depth_model or DepthModel()
    ymin, xmin, ymax, xmax = check_box(box)
    K = frame.K
    u0, v0 = normalized_to_pixel(ymin, xmin, K)
    u1, v1 = normalized_to_pixel(ymax, xmax, K)
    cu, cv, hu, hv = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) / 2 * inner, (v1 - v0) / 2 * inner
    lo_u, hi_u = int(np.floor(cu - hu)), int(np.ceil(cu + hu))
    lo_v, hi_v = int(np.floor(cv - hv)), int(np.ceil(cv + hv))
    lo_u, lo_v = max(lo_u, 0), max(lo_v, 0)
    hi_u, hi_v = min(hi_u, K.width - 1), min(hi_v, K.height - 1)
    if hi_u < lo_u or hi_v < lo_v:
        return None
    vv, uu = np.mgrid[lo_v:hi_v + 1, lo_u:hi_u + 1]
    z = frame.depth[vv, uu]
    keep = np.isfinite(z) & (z > .05)
    if mask is not None:
        keep &= np.asarray(mask, bool)[vv, uu]
    if keep.sum() < min_points:
        return None
    surface = role == "support_surface"
    uu, vv, zz = uu[keep], vv[keep], z[keep]
    pts = K.unproject(uu, vv, zz) @ frame.T_world_cam[:3, :3].T + frame.T_world_cam[:3, 3]
    masked = np.zeros(len(pts), dtype=bool)
    for center, radius in exclude_spheres:
        masked |= np.linalg.norm(pts - center, axis=1) <= radius
    masked_px = int(masked.sum())
    masked_frac = masked_px / len(pts)
    if masked_px and len(pts) - masked_px >= min_points:
        pts, zz = pts[~masked], zz[~masked]

    modes, occlusion = 1, 0.
    if surface:
        inliers, modes, occlusion = _support_plane(pts[:, 2], surface_z_prior)
        pts, zz = pts[inliers], zz[inliers]
    elif mask is None:
        near = np.percentile(zz, 20)
        fg = zz <= near + max(band_m, .12 * near)
        pts, zz = pts[fg], zz[fg]
    if len(pts) < min_points:
        return None
    occlusion = max(occlusion, masked_frac)
    centre = pts.mean(0)
    if surface:
        centre[2] = np.median(pts[:, 2])
    n = len(pts)
    spread = np.cov(pts.T) / n if n > 3 else np.zeros((3, 3))
    zc = float(np.median(zz))
    cov = spread + pixel_covariance(frame, cu, cv, zc, sigma_px, depth_model)
    if surface:
        cov += np.eye(3) * SURFACE_VARIANCE_FLOOR
        if occlusion > .25:
            cov *= 1 / max(.1, 1 - occlusion)
    elif along_ray_m:
        ray = centre[:2] - frame.eye[:2]
        centre[:2] += along_ray_m * ray / max(np.linalg.norm(ray), 1e-9)
    out = centre, (cov + cov.T) / 2, n
    if return_info:
        return (*out, dict(depth_modes=modes, occlusion_ratio=occlusion, support_px=n, self_masked_px=masked_px))
    return out


# ---------------------------------------------------------------- detections and belief updates
@dataclass
class Detection:
    label: str
    box: list | None = None          # [ymin, xmin, ymax, xmax] in [0, 1000]
    point: list | None = None        # [y, x] in [0, 1000]
    score: float = 1.0
    mask: np.ndarray | None = field(default=None, repr=False)   # optional pixel mask (offline grounder)
    sigma_px: float = 1.5
    truncated: bool = False

    @property
    def border_clipped(self):
        if self.box is None:
            return False
        ymin, xmin, ymax, xmax = self.box
        return bool(min(ymin, xmin) <= 8 or max(ymax, xmax) >= 992)

    def quality(self, pixels):
        return {"truncated": bool(self.truncated or self.border_clipped),
                "border_clipped": self.border_clipped, "pixels": int(pixels),
                "box": None if self.box is None else np.asarray(self.box).tolist()}


def localize(frame, detection, depth_model=None, along_ray_m=0., *, role: str = "solid_object",
             surface_z_prior: float | None = None, return_info: bool = False, exclude_spheres=()):
    """World estimate of a detection: its box (preferred) or its point. Surfaces require a box."""
    out = None
    if detection.box is not None:
        out = backproject_box(frame, detection.box, detection.mask, detection.sigma_px, depth_model,
                              along_ray_m=along_ray_m, role=role, surface_z_prior=surface_z_prior,
                              return_info=return_info, exclude_spheres=exclude_spheres)
    if out is None and detection.point is not None and role != "support_surface":
        point = backproject_point(frame, detection.point, detection.sigma_px, depth_model=depth_model)
        if point is not None:
            out = (*point, 1)
            if return_info:
                out = (*out, dict(depth_modes=1, occlusion_ratio=0., support_px=1, self_masked_px=0))
    if out is None:
        return None
    xyz, cov, n, *info = out
    if detection.truncated or detection.border_clipped:
        # Missing extent biases the centroid even with many valid depth samples.
        cov = cov + np.eye(3) * .10 ** 2
    return xyz, cov, n, *info


def min_area_yaw(xy, step_deg=1.):
    """Heading (mod 90 degrees, in [0, pi/2)) of the minimum-area rectangle around 2D points."""
    xy = np.asarray(xy, float)
    xy = xy - xy.mean(0)
    angles = np.radians(np.arange(0., 90., step_deg))
    c, s = np.cos(angles), np.sin(angles)
    a = xy[:, :1] * c + xy[:, 1:] * s          # (N, A) along each candidate axis
    b = -xy[:, :1] * s + xy[:, 1:] * c
    area = (np.ptp(a, 0)) * (np.ptp(b, 0))
    return float(angles[int(np.argmin(area))])


def upright_geometry(frame, detection, table_z=(.3, 1.3), annulus_m=(.07, .40), min_table_points=30):
    """Grasp geometry of an object standing on a table, from one RGB-D frame (onboard signals only).

    The object's pixels (its mask, else the foreground of its box) give its top: the 97th height percentile
    and the centre of the points within 1.2 cm of it. The supporting surface is the densest 1 cm height bin
    of the frame's points in an annulus around that centre, below the top. Returns a dict with ``grasp``
    (top-face centre at mid-height: the axis point a side grasp aims at), ``top``, ``surface_z``,
    ``height_m``, ``yaw`` (the top's rectangle heading, mod 90 degrees) and ``table_yaw`` (the table top's
    rectangle heading near the object), or None."""
    pts = frame.points()
    valid = np.isfinite(pts[..., 2])
    if detection.mask is not None:
        sel = np.asarray(detection.mask, bool) & valid
    elif detection.box is not None:
        ymin, xmin, ymax, xmax = check_box(detection.box)
        u0, v0 = normalized_to_pixel(ymin, xmin, frame.K)
        u1, v1 = normalized_to_pixel(ymax, xmax, frame.K)
        sel = np.zeros(valid.shape, bool)
        sel[max(int(v0), 0):int(np.ceil(v1)) + 1, max(int(u0), 0):int(np.ceil(u1)) + 1] = True
        sel &= valid
        z_cam = np.where(sel, frame.depth, np.nan)
        if np.isfinite(z_cam).sum() < 6:
            return None
        near = np.nanpercentile(z_cam, 20)
        sel &= frame.depth <= near + max(.12, .12 * near)
    else:
        return None
    obj = pts[sel]
    if len(obj) < 6:
        return None
    centre = np.median(obj[:, :2], 0)
    obj = obj[np.linalg.norm(obj[:, :2] - centre, axis=1) < .25]
    if len(obj) < 6:
        return None
    top_z = float(np.percentile(obj[:, 2], 97))
    band = obj[obj[:, 2] > top_z - .012]
    centre = np.median(band[:, :2], 0) if len(band) >= 5 else np.median(obj[:, :2], 0)
    allp = pts[valid & ~sel]
    d = np.linalg.norm(allp[:, :2] - centre, axis=1)
    ring = allp[(d > annulus_m[0]) & (d < annulus_m[1]) & (allp[:, 2] < top_z - .02)
                & (allp[:, 2] > table_z[0]) & (allp[:, 2] < table_z[1])]
    if len(ring) >= min_table_points:
        bins = np.floor(ring[:, 2] / .01).astype(int)
        values, counts = np.unique(bins, return_counts=True)
        mode = values[np.argmax(counts)]
        surface = float(np.median(ring[np.abs(bins - mode) <= 1, 2]))
    else:
        surface = float(np.percentile(obj[:, 2], 3))
    height = max(top_z - surface, .01)
    return {"grasp": [float(centre[0]), float(centre[1]), surface + height / 2], "top": [*map(float, centre), top_z],
            "surface_z": surface, "height_m": float(height),
            "yaw": min_area_yaw(band[:, :2]) if len(band) >= 8 else None,
            "table_yaw": table_yaw_at(frame, [centre[0], centre[1], surface], pts),
            "pixels": int(sel.sum()), "table_points": int(len(ring))}


def table_yaw_at(frame, xyz, pts=None, tol_m=.015, radius_m=1.2, min_points=50):
    """Heading (mod 90 degrees) of the table top through ``xyz``: the minimum-area rectangle of the frame's
    points at that height within ``radius_m``. None when too little of the table is in view."""
    pts = frame.points() if pts is None else pts
    flat = pts.reshape(-1, 3)
    flat = flat[np.isfinite(flat[:, 2])]
    near = flat[(np.abs(flat[:, 2] - xyz[2]) < tol_m) & (np.linalg.norm(flat[:, :2] - np.asarray(xyz[:2]), axis=1)
                                                          < radius_m)]
    return min_area_yaw(near[:, :2]) if len(near) >= min_points else None


def facing(table_yaw, approach):
    """The table-rectangle axis (table_yaw + k pi/2) closest to the approach bearing; the bearing itself
    without a table estimate."""
    if table_yaw is None:
        return float(approach)
    options = table_yaw + np.arange(4) * np.pi / 2
    error = np.abs(np.angle(np.exp(1j * (options - approach))))
    return float(options[np.argmin(error)])


def observe(graph, belief_cls, key, xyz, cov, stamp_s, reset_after_m=None):
    """Fuse a visual fix into a Kinex BeliefGraph node, creating it on first sight. A fix that disagrees by
    more than ``reset_after_m`` (an object that moved) re-initialises the node instead of averaging."""
    if not np.isfinite(stamp_s):
        return {"key": key, "action": "rejected"}
    if key not in graph.objects:
        graph.add(belief_cls(key, np.asarray(xyz, float), np.asarray(cov, float)))
        graph[key].last_seen_t = float(stamp_s)
        graph[key].revision = graph[key].view_count = 1
        return {"key": key, "action": "add"}
    node = graph[key]
    if stamp_s < node.last_seen_t:
        return {"key": key, "action": "rejected"}
    if reset_after_m is not None and np.linalg.norm(node.pos_mean - xyz) > reset_after_m:
        if stamp_s == node.last_seen_t:
            return {"key": key, "action": "rejected"}
        fix = belief_cls(key, xyz, cov)
        node.revision += 1
        node.view_count += 1
        node.pos_mean, node.pos_cov_3x3 = fix.pos_mean, fix.pos_cov_3x3
        node.observed_valid = True
        node.last_seen_t = float(stamp_s)
        return {"key": key, "action": "reset"}
    ok = graph.observe_visual(key, xyz, cov, float(stamp_s), simultaneous=True)
    return {"key": key, "action": "fuse" if ok else "rejected"}


# ---------------------------------------------------------------- AgX palette (mirrors kinex-sim render.agx_display)
_AGX_IN = np.array([[.842479062253094, .0423282422610123, .0423756549057051],
                    [.0784335999999992, .878468636469772, .0784336],
                    [.0792237451477643, .0791661274605434, .879142973793104]])
_AGX_OUT = np.array([[1.19687900512017, -.0528968517574562, -.0529716355144438],
                     [-.0980208811401368, 1.15190312990417, -.0980434501171241],
                     [-.0990297440797205, -.0989611768448433, 1.15107367264116]])
_AGX_EV = (-12.47393, 4.026069)


def agx_display(hdr):
    """Scene-linear Rec.709 -> 8-bit sRGB through the kinex-sim AgX approximation (sensor streams)."""
    rgb = np.clip(np.nan_to_num(np.asarray(hdr, np.float32)[..., :3], nan=0., posinf=0.), 1e-10, None)
    x = np.clip(np.log2(rgb @ _AGX_IN), *_AGX_EV)
    x = (x - _AGX_EV[0]) / (_AGX_EV[1] - _AGX_EV[0])
    x2 = x * x
    x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + .4298 * x2 + .1191 * x - .00232
    linear = np.clip(np.clip(x, 0, 1) ** 2.2 @ _AGX_OUT, 0, 1)
    encoded = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


# The g1_newton palette (perception.COLOURS, MARKERS) and vega desk props.
PALETTE = {"red": (.86, .22, .16), "orange": (.95, .55, .10), "blue": (.20, .45, .85), "purple": (.55, .20, .70),
           "green": (.12, .62, .35), "yellow": (.92, .80, .12), "teal": (.04, .55, .62),
           "magenta": (.85, .12, .55), "lime": (.55, .85, .10)}


def hue_saturation(rgb):
    x = np.asarray(rgb, float) / 255.
    hi, lo = x.max(-1), x.min(-1)
    delta = np.maximum(hi - lo, 1e-9)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = np.where(hi == r, ((g - b) / delta) % 6, np.where(hi == g, (b - r) / delta + 2, (r - g) / delta + 4))
    return hue * 60., (hi - lo) / np.maximum(hi, 1e-9)


def palette_hues(exposure=2.):
    """Each palette colour's hue as the camera shows it: lit at a typical indoor level, then AgX."""
    out = {}
    for name, value in PALETTE.items():
        d = agx_display((srgb_to_linear(value) * exposure)[None, None])
        out[name] = float(hue_saturation(d)[0][0, 0])
    return out


HUES = palette_hues()


def _box_of(mask, K):
    v, u = np.nonzero(mask)
    ymin, xmin = pixel_to_normalized(u.min() - .5, v.min() - .5, K)
    ymax, xmax = pixel_to_normalized(u.max() + .5, v.max() + .5, K)
    cy, cx = pixel_to_normalized(u.mean(), v.mean(), K)
    clip = lambda a: float(np.clip(a, 0, SCALE))   # noqa: E731
    return [clip(ymin), clip(xmin), clip(ymax), clip(xmax)], [clip(cy), clip(cx)]


class OfflineGrounder:
    """Deterministic zero-key grounder. A query names a palette colour ('red block', 'teal mat',
    'magenta button'); the answer lists connected components of that hue, largest first, as normalised
    boxes and points with their pixel masks. ``latency_s`` models a remote model's response time on the
    caller's clock (0 for unit tests)."""

    def __init__(self, clock=None, latency_s=0., hue_tol_deg=22., min_saturation=.3, min_pixels=6):
        self.clock, self.latency_s = clock, latency_s
        self.hue_tol, self.min_sat, self.min_pixels = hue_tol_deg, min_saturation, min_pixels
        self.calls = 0

    @staticmethod
    def colour_of(query):
        words = re.findall(r"[a-z]+", query.lower())
        return next((w for w in words if w in PALETTE), None)

    def detect(self, frame, query):
        from scipy import ndimage
        colour = self.colour_of(query)
        if colour is None:
            return []
        hue, sat = hue_saturation(frame.rgb)
        names = list(HUES)
        distance = np.stack([np.abs((hue - HUES[n] + 180.) % 360. - 180.) for n in names])
        nearest = np.argmin(distance, 0) == names.index(colour)
        mask = nearest & (distance[names.index(colour)] < self.hue_tol) & (sat > self.min_sat) \
            & (frame.rgb.max(-1) > 25)
        labels, n = ndimage.label(mask)
        out = []
        for k in range(1, n + 1):
            m = labels == k
            count = int(m.sum())
            if count < self.min_pixels:
                continue
            box, point = _box_of(m, frame.K)
            out.append(Detection(f"{colour} {query.split()[-1]}" if " " in query else colour, box, point,
                                 score=float(min(1., count / 400.)), mask=m))
        return sorted(out, key=lambda d: -int(d.mask.sum()))

    async def ground(self, frame, query):
        self.calls += 1
        if self.latency_s and self.clock is not None:
            await self.clock.sleep(self.latency_s)
        return self.detect(frame, query)


# ---------------------------------------------------------------- VLM HTTP / Codex CLI adapter
PROMPT = (
    "Locate: {query}. Answer with JSON only: a list of objects "
    '[{{"label": str, "box_2d": [ymin, xmin, ymax, xmax], "point": [y, x], "score": 0..1, "truncated": bool}}] '
    "with every coordinate normalised to 0-1000 over the image height (y) and width (x). "
    'Set "truncated": true if the object touches or is clipped by any image border or heavily occluded so its full centre is uncertain. '
    "Answer [] if it is not visible."
)


def encode_png(rgb):
    """Minimal RGB8 PNG encoder (no imaging dependency)."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def parse_detections(text, sigma_px=6.):
    """Detections from a model's JSON reply (code fences and a wrapping object tolerated)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    data = json.loads(text)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    out = []
    for item in data:
        box = item.get("box_2d") or item.get("box")
        point = item.get("point")
        box = check_box(box).tolist() if box is not None else None
        point = check_point(point).tolist() if point is not None else None
        if box is None and point is None:
            continue
        if point is None:
            point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        out.append(Detection(str(item.get("label", "")), box, point, float(item.get("score", 1.)),
                             sigma_px=sigma_px, truncated=bool(item.get("truncated", False))))
    return out


def _find_codex(env=None):
    env = os.environ if env is None else env
    cand = shutil.which("codex", path=env.get("PATH"))
    if cand:
        return cand
    local = Path.home() / ".local/bin/codex"
    return str(local) if local.is_file() else None


class VLMGrounder:
    DEFAULTS = {"gemini": ("https://generativelanguage.googleapis.com", "gemini-2.5-flash"),
                "openai": ("https://api.openai.com", "gpt-4.1-mini"),
                "ollama": ("http://127.0.0.1:11434", "qwen2.5vl"),
                "codex": ("codex", "gpt-6.3-astra")}

    def __init__(self, provider=None, model=None, base_url=None, api_key=None, timeout_s=None,
                 env=None, reasoning_effort=None, codex_bin=None):
        env = os.environ if env is None else env
        explicit = provider or env.get("AGENTIC_VLM_PROVIDER")
        if explicit:
            self.provider = explicit.lower()
        else:
            has_http_key = any(env.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"))
            self.provider = "gemini" if (has_http_key or not _find_codex(env)) else "codex"
        if self.provider not in self.DEFAULTS:
            raise ValueError(f"AGENTIC_VLM_PROVIDER must be one of {sorted(self.DEFAULTS)}")
        default_url, default_model = self.DEFAULTS[self.provider]
        if self.provider == "ollama":
            default_url = env.get("OLLAMA_HOST", default_url)
        self.base_url = (base_url or env.get("AGENTIC_VLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or env.get("AGENTIC_VLM_MODEL") or default_model
        self.reasoning_effort = (reasoning_effort or env.get("AGENTIC_VLM_EFFORT") or "low").lower()
        keys = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "openai": ("OPENAI_API_KEY",), "ollama": (), "codex": ()}
        self.api_key = api_key or next((env[k] for k in keys[self.provider] if env.get(k)), None)
        if self.provider not in ("ollama", "codex") and not self.api_key:
            raise ValueError(f"{self.provider} needs {' or '.join(keys[self.provider])}")
        self.codex_bin = codex_bin or _find_codex(env)
        if self.provider == "codex" and not self.codex_bin:
            raise ValueError("codex CLI not found in PATH or ~/.local/bin/codex")
        self.timeout_s = float(timeout_s if timeout_s is not None else (45. if self.provider == "codex" else 20.))
        self.calls = 0
        self.errors = 0
        self.latencies_s = []

    def request(self, frame, query):
        """(url, headers, body) of one grounding request."""
        if self.provider == "codex":
            raise ValueError("codex provider executes via local codex CLI rather than HTTP")
        image = base64.b64encode(encode_png(frame.rgb)).decode()
        prompt = PROMPT.format(query=query)
        if self.provider == "gemini":
            url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
            body = {"contents": [{"parts": [{"text": prompt},
                                            {"inline_data": {"mime_type": "image/png", "data": image}}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
            return url, {"x-goog-api-key": self.api_key}, body
        if self.provider == "openai":
            body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]}]}
            return f"{self.base_url}/v1/chat/completions", {"Authorization": f"Bearer {self.api_key}"}, body
        body = {"model": self.model, "stream": False, "format": "json", "options": {"temperature": 0},
                "messages": [{"role": "user", "content": prompt, "images": [image]}]}
        return f"{self.base_url}/api/chat", {}, body

    def reply_text(self, reply):
        if self.provider == "gemini":
            return reply["candidates"][0]["content"]["parts"][0]["text"]
        if self.provider == "openai":
            return reply["choices"][0]["message"]["content"]
        return reply["message"]["content"]

    def _detect_codex(self, frame, query):
        prompt = PROMPT.format(query=query)
        png = encode_png(frame.rgb)
        img_f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        out_f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        img_path, out_path = Path(img_f.name), Path(out_f.name)
        img_f.write(png)
        img_f.close()
        out_f.close()
        t0 = time.perf_counter()
        try:
            cmd = [
                self.codex_bin, "exec",
                "-m", self.model,
                "-c", f'model_reasoning_effort="{self.reasoning_effort}"',
                "--sandbox", "read-only",
                "--ephemeral",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "-i", str(img_path),
                "-o", str(out_path),
                prompt,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
            self.latencies_s.append(time.perf_counter() - t0)
            if proc.returncode != 0 or not out_path.is_file():
                self.errors += 1
                return []
            text = out_path.read_text().strip()
            if not text:
                self.errors += 1
                return []
            return parse_detections(text, sigma_px=.008 * max(frame.K.width, frame.K.height))
        except (subprocess.SubprocessError, ValueError, json.JSONDecodeError):
            self.latencies_s.append(time.perf_counter() - t0)
            self.errors += 1
            return []
        finally:
            img_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    def detect(self, frame, query):
        if self.provider == "codex":
            return self._detect_codex(frame, query)
        t0 = time.perf_counter()
        url, headers, body = self.request(frame, query)
        message = urllib.request.Request(url, json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(message, timeout=self.timeout_s) as response:
            reply = json.loads(response.read())
        self.latencies_s.append(time.perf_counter() - t0)
        return parse_detections(self.reply_text(reply), sigma_px=.008 * max(frame.K.width, frame.K.height))

    async def ground(self, frame, query):
        self.calls += 1
        # A blocking HTTP / subprocess call runs in a worker thread: the event loop (watcher, reflex) keeps running.
        return await asyncio.to_thread(self.detect, frame, query)


def make_grounder(kind="offline", clock=None, latency_s=0., provider=None, model=None, effort=None):
    if kind == "offline":
        return OfflineGrounder(clock, latency_s)
    if kind == "vlm":
        return VLMGrounder(provider=provider, model=model, reasoning_effort=effort)
    if kind == "codex":
        return VLMGrounder(provider="codex", model=model, reasoning_effort=effort)
    raise ValueError(f"unknown grounder {kind}")
