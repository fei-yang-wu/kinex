"""Onboard sensor records shared by the watcher, the grounder and the mapper.

Every field here exists on the real robots: an 8-bit RGB image and a
registered depth image (metres to the image plane) from an onboard camera,
its pinhole intrinsics, the camera's optical pose (x right, y down, z
forward) from forward kinematics and odometry, the base odometry, and the
hand's normal-force tactile channels. No simulator object pose enters.

Pixel convention. Pixel index u covers the continuous image interval
[u, u + 1). The camera ray of index u is x = (u + pixel_offset - cx) / fx.
Both kinex-sim robots publish cx = (w - 1) / 2. g1_newton's perception adds
0.5 (pixel_offset = 0.5), vega_wuji's back-projection adds nothing
(pixel_offset = 0). The two differ by half a pixel; check this against the
live ovrtx frames before trusting sub-pixel accuracy.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pixel_offset: float = 0.0

    @classmethod
    def from_fov(cls, width, height, fovy_deg, pixel_offset=0.0):
        """Square pixels from the vertical field of view, centre at the pixel-index middle (kinex-sim)."""
        f = float(.5 * height / np.tan(np.radians(fovy_deg) / 2))
        return cls(int(width), int(height), f, f, (width - 1) / 2., (height - 1) / 2., float(pixel_offset))

    def rays(self):
        """Camera-frame rays (H, W, 3) through each pixel centre, scaled so that z = 1."""
        v, u = np.mgrid[0:self.height, 0:self.width].astype(float)
        return np.stack([(u + self.pixel_offset - self.cx) / self.fx,
                         (v + self.pixel_offset - self.cy) / self.fy, np.ones_like(u)], -1)

    def unproject(self, u, v, z):
        """Optical-frame points of pixel-index coordinates (float allowed) at depth z."""
        u, v, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(z, float))
        return np.stack([(u + self.pixel_offset - self.cx) / self.fx * z,
                         (v + self.pixel_offset - self.cy) / self.fy * z, z], -1)

    def project(self, points_cam):
        """Pixel-index coordinates (u, v) and depth of optical-frame points."""
        p = np.asarray(points_cam, float)
        z = p[..., 2]
        return p[..., 0] / z * self.fx + self.cx - self.pixel_offset, p[..., 1] / z * self.fy + self.cy - self.pixel_offset, z


def quat_to_matrix(xyzw):
    x, y, z, w = np.asarray(xyzw, float) / np.linalg.norm(xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R):
    """Scalar-last quaternion of a rotation matrix (Shepperd's method)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0., 0., 0., (R[k, j] - R[j, k]) / s]
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q if q[3] >= 0 else -q


def pose_matrix(position, xyzw):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_matrix(xyzw), np.asarray(position, float)
    return T


def yaw_of(xyzw):
    x, y, z, w = xyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def look_optical(eye, target, up=(0., 0., 1.)):
    """Optical camera-to-world matrix (x right, y down, z forward) looking from eye at target."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


@dataclass(frozen=True, eq=False)
class RGBDFrame:
    """One synchronised onboard capture. stamp_s is the robot clock at exposure."""
    camera: str
    stamp_s: float
    rgb: np.ndarray
    depth: np.ndarray
    K: Intrinsics
    T_world_cam: np.ndarray
    tactile_N: np.ndarray = field(default_factory=lambda: np.zeros(0))
    base_pose: np.ndarray = field(default_factory=lambda: np.zeros(3))   # odometry x, y, yaw
    seq: int = 0

    def valid(self, min_depth=.05, max_depth=8.):
        d = self.depth
        return np.isfinite(d) & (d > min_depth) & (d < max_depth)

    def points(self, stride=1):
        """World points (h, w, 3) of the depth image (NaN where depth is missing)."""
        rays = self.K.rays()[::stride, ::stride]
        d = np.where(self.valid(), self.depth, np.nan)[::stride, ::stride]
        cam = rays * d[..., None]
        return cam @ self.T_world_cam[:3, :3].T + self.T_world_cam[:3, 3]

    @property
    def eye(self):
        return self.T_world_cam[:3, 3]
