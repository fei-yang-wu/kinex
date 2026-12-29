"""Shot definitions for the offline cinema preview (numpy only).

SIMULATION-ONLY OFFLINE RENDERING. Camera placement reads the recorded
50 Hz trajectory; nothing here feeds perception, control or habits.

Cameras are physical: a full-frame 16:9 gate (36 x 20.25 mm), a focal length
in millimetres, an aperture for depth of field and an exposure triple
(f-stop, ISO, shutter time) that sets the image scale. The world is Z-up in
metres. The room's south wall (y = 0) is the open fourth wall; the robot faces
+x toward the stands, so cameras on the south side see its right (grasping)
side.
"""
import numpy as np

GATE_MM = (36.0, 20.25)
GRASP_WRIST_M = np.array([.21, .062, 0.])  # kinex/script/halo/tactile.py, right_wrist_yaw_link frame
# One scene exposure for every shot: EV100 5.4 (a daylit interior), shutter
# 1/50 s. Each camera's exposure f-stop equals its lens f-stop (the one that
# sets its depth of field) and the ISO makes up the difference.
EV100 = 5.4
SHUTTER_S = 1 / 50


def exposure(fstop):
    return dict(fstop=fstop, time=SHUTTER_S, iso=float(100 * fstop ** 2 / (SHUTTER_S * 2 ** EV100)))


def frame_at(trajectory, t):
    return int(np.argmin(np.abs(np.asarray(trajectory["time_s"]) - t)))


def body(trajectory, name):
    return list(trajectory["body_names"]).index(name)


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose(trajectory, frame, name):
    i = body(trajectory, name)
    T = np.eye(4)
    T[:3, :3] = rotation(trajectory["xquat"][frame, i])
    T[:3, 3] = trajectory["xpos"][frame, i]
    return T


def grasp_point(trajectory, frame):
    T = pose(trajectory, frame, "right_wrist_yaw_link")
    return T[:3, :3] @ GRASP_WRIST_M + T[:3, 3]


def look_at(eye, target, up=(0, 0, 1)):
    """Camera-to-world matrix (column vectors) for a USD camera: -Z forward, +Y up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, true_up, -forward, eye
    return T


def from_frame(pos, forward, up):
    """Camera-to-world matrix from an OpenGL camera frame (MuJoCo's scene camera)."""
    forward = np.asarray(forward, float) / np.linalg.norm(forward)
    up = np.asarray(up, float)
    up = up - forward * (up @ forward)
    up /= np.linalg.norm(up)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(forward, up), up, -forward, pos
    return T


def vertical_fov(focal_mm, gate=GATE_MM):
    return float(np.degrees(2 * np.arctan(gate[1] / (2 * focal_mm))))


def focal_for(vertical_fov_deg, gate=GATE_MM):
    return float(gate[1] / (2 * np.tan(np.radians(vertical_fov_deg) / 2)))


def hero(trajectory):
    """The three look-development stills. Times come from the re-aim episode:
    attempt 2 closes at 21.5 s, the grasp is confirmed by 22.0 s, the block
    leaves the stand at 23.8 s and is 6 cm up at 24.2 s."""
    shots = {}
    f = frame_at(trajectory, 22.0)
    obj = trajectory["xpos"][f, body(trajectory, "dex_object")]
    target = np.array([4.02, 2.50, .82])
    eye = target + np.array([3.9 * .5, -3.9 * .866, .42])  # keeps the potted tree at (4.3, 0.4) out of frame
    shots["hero_wide"] = dict(frame=f, eye=eye, target=target, focal_mm=50.0, fstop=5.6,
                              focus_m=float(np.linalg.norm(obj - eye)))
    f = frame_at(trajectory, 24.2)  # block 6 cm off the stand top
    obj = trajectory["xpos"][f, body(trajectory, "dex_object")]
    target = obj + np.array([-.12, .05, .02])
    eye = obj + np.array([2.6 * .5, -2.6 * .866, .14])
    shots["hero_mid_grasp"] = dict(frame=f, eye=eye, target=target, focal_mm=85.0, fstop=2.0,
                                   focus_m=float(np.linalg.norm(obj - eye)))
    f = frame_at(trajectory, 22.6)
    grasp = grasp_point(trajectory, f)
    view = np.array([.62, -.72, .30])
    eye = grasp + .62 * view / np.linalg.norm(view)
    shots["hero_macro_hand"] = dict(frame=f, eye=eye, target=grasp, focal_mm=100.0, fstop=5.6,
                                    focus_m=float(np.linalg.norm(grasp - eye)), aim=grasp)
    for shot in shots.values():
        shot["resolution"] = (1920, 1080)
        shot["camera_to_world"] = look_at(shot["eye"], shot["target"])
    return shots


def parity(trajectory):
    """A real grasp frame (attempt 2, opposed grasp confirmed) from a 3/4 front-right view."""
    f = frame_at(trajectory, 22.0)
    obj = trajectory["xpos"][f, body(trajectory, "dex_object")]
    return dict(frame=f, resolution=(1280, 720), vertical_fov_deg=vertical_fov(40.0),
                eye=(obj + np.array([1.55, -1.25, .55])).tolist(), target=(obj + np.array([-.25, .02, -.05])).tolist())
