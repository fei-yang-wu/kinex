"""Offline camera plan for the full-episode film (numpy only).

SIMULATION-ONLY OFFLINE RENDERING. Frames are every 2nd recorded 50 Hz tick
(stride 2 = exactly 25 fps, no temporal interpolation): frame i shows tick
2i + 1. Camera paths are smoothed offline with a zero-phase filter: the raw
signal is advanced by a look-ahead, then run forward and backward through two
cascaded first-order smoothers (a critically damped response with no lag).

The main camera blends a 50 mm architectural wide framing (approach and
whole-body moves) and an 85 mm editorial medium framing (grasp, miss and
re-aim, lift, transfer, placement) as a continuous dolly-zoom. It stays on the
open (south) side of the room. The macro camera looks at the grasp point
GRASP = [0.21, 0.062, 0] in right_wrist_yaw_link from a fixed world offset.

Framing uses the robot's own link poses (pelvis, torso, right wrist), never
the object's simulator pose.

  python film_plan.py <trajectory.npz> <build_dir> <frames.jsonl>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots  # noqa: E402

STRIDE = 2
FPS = 25
LOOK_AHEAD_S = .5
MAIN = dict(width=1920, height=1080, fstop=2.8)
MACRO = dict(width=640, height=360, focal_mm=100.0, fstop=5.6, distance_m=.62, view=(.62, -.72, .30))
MEDIUM_PHASES = {"pre-shape", "pre-grasp", "align", "close", "reopen", "retract", "lift", "tuck", "carry", "raise",
                 "step in", "extend", "lower", "release", "withdraw"}
MACRO_PHASES = {"pre-shape", "align", "close", "lift", "lower", "release"}
WIDE = dict(focal_mm=50.0, distance_m=4.3, azimuth_deg=32.0, height_m=1.36)
MEDIUM = dict(focal_mm=85.0, distance_m=2.95, azimuth_deg=27.0, height_above_m=.26)
MAX_CAMERA_Y = -.1  # stay outside the open south wall line (y = 0)


def smooth(x, dt, tau, look_ahead=0.0):
    """Zero-phase critically damped smoothing along axis 0."""
    x = np.asarray(x, float)
    shift = int(round(look_ahead / dt))
    if shift:
        x = np.concatenate([x[shift:], np.repeat(x[-1:], shift, 0)])
    a = dt / (tau + dt)

    def run(y):
        out = np.empty_like(y)
        s = y[0]
        for i in range(len(y)):
            s = s + a * (y[i] - s)
            out[i] = s
        return out
    for _ in range(2):  # forward + backward, twice: critically damped, zero phase
        x = run(run(x)[::-1])[::-1]
    return x


def intrinsics(focal_mm, width, height):
    fx = focal_mm / shots.GATE_MM[0] * width
    fy = focal_mm / shots.GATE_MM[1] * height
    return [[fx, 0., width / 2], [0., fy, height / 2], [0., 0., 1.]]


def opencv(T_usd):
    """USD camera (x right, y up, looks down -z) to OpenCV (x right, y down, looks down +z)."""
    return T_usd @ np.diag([1., -1., -1., 1.])


def runs(mask, min_gap, min_len):
    """Fill gaps shorter than min_gap ticks, then drop runs shorter than min_len."""
    m = mask.copy()
    idx = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
    starts, ends = idx[::2], idx[1::2]
    for e, s in zip(ends[:-1], starts[1:]):
        if s - e < min_gap:
            m[e:s] = True
    idx = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
    for s, e in zip(idx[::2], idx[1::2]):
        if e - s < min_len:
            m[s:e] = False
    return m


def plan(trajectory_path, build, out):
    t = np.load(trajectory_path)
    dt = float(t["dt"])
    time = t["time_s"]
    n = len(time)
    phase = np.array([str(p) for p in t["phase"]])
    names = list(t["body_names"])
    pelvis = t["xpos"][:, names.index("pelvis")]
    torso = t["xpos"][:, names.index("torso_link")]
    grasp = np.array([shots.grasp_point(t, k) for k in range(n)])
    tactile = [json.loads(str(s)) for s in t["tactile_json"]]
    touching = np.array([any(z["active"] for z in s["zones"].values()) for s in tactile])
    # Shot blend: 0 = wide, 1 = medium.
    medium_raw = runs(np.isin(phase, list(MEDIUM_PHASES)), int(1.5 / dt), int(1.0 / dt)).astype(float)
    b = np.clip(smooth(medium_raw, dt, .42, LOOK_AHEAD_S), 0, 1)
    wide_target = np.column_stack([.5 * pelvis[:, :2] + .5 * grasp[:, :2], np.full(n, .80)])
    medium_target = .3 * torso + .7 * grasp + np.array([-.05, .02, .04])
    target = smooth((1 - b)[:, None] * wide_target + b[:, None] * medium_target, dt, .35, LOOK_AHEAD_S)
    focal = WIDE["focal_mm"] + (MEDIUM["focal_mm"] - WIDE["focal_mm"]) * b
    az = np.radians(WIDE["azimuth_deg"] + (MEDIUM["azimuth_deg"] - WIDE["azimuth_deg"]) * b)
    direction = np.column_stack([np.sin(az), -np.cos(az)])
    distance = WIDE["distance_m"] + (MEDIUM["distance_m"] - WIDE["distance_m"]) * b
    # Keep the camera on the open side: push back along the view direction.
    distance = np.maximum(distance, (target[:, 1] - MAX_CAMERA_Y) / np.cos(az))
    distance = smooth(distance, dt, .35)
    height = (1 - b) * WIDE["height_m"] + b * (target[:, 2] + MEDIUM["height_above_m"])
    eye = np.column_stack([target[:, :2] + direction * distance[:, None], height])
    eye[:, 1] = np.minimum(eye[:, 1], MAX_CAMERA_Y)
    focus = np.linalg.norm(smooth(.4 * torso + .6 * grasp, dt, .35, LOOK_AHEAD_S) - eye, axis=1)
    # Macro cutaway: active by phase or any onboard tactile zone, with hysteresis.
    # The first "align" (2.76 s) aims the head for RGB-D perception, not the hand: the
    # cutaway starts with the first hand pre-shape.
    manipulating = np.arange(n) >= np.flatnonzero(phase == "pre-shape")[0]
    macro_active = runs((np.isin(phase, list(MACRO_PHASES)) & manipulating) | touching, int(.6 / dt), int(.8 / dt))
    aim = smooth(grasp, dt, .12)
    view = np.array(MACRO["view"]) / np.linalg.norm(MACRO["view"])
    macro_eye = aim + MACRO["distance_m"] * view
    frames = []
    for i, k in enumerate(range(1, n, STRIDE)):
        T_main = shots.look_at(eye[k], target[k])
        T_macro = shots.look_at(macro_eye[k], aim[k])
        frames.append(dict(
            frame=i, tick=k, time_s=round(float(time[k]), 4), phase=phase[k],
            main=dict(shot="wide" if b[k] < .05 else "medium" if b[k] > .95 else "transition",
                      blend_medium=round(float(b[k]), 4), focal_mm=round(float(focal[k]), 4),
                      fstop=MAIN["fstop"], focus_m=round(float(focus[k]), 4),
                      exposure=shots.exposure(MAIN["fstop"]), width=MAIN["width"], height=MAIN["height"],
                      K=intrinsics(focal[k], MAIN["width"], MAIN["height"]),
                      T_world_cam=opencv(T_main).tolist(), T_world_cam_usd=T_main.tolist(),
                      eye=eye[k].tolist(), target=target[k].tolist()),
            macro=dict(active=bool(macro_active[k]), focal_mm=MACRO["focal_mm"], fstop=MACRO["fstop"],
                       focus_m=MACRO["distance_m"], exposure=shots.exposure(MACRO["fstop"]),
                       width=MACRO["width"], height=MACRO["height"],
                       K=intrinsics(MACRO["focal_mm"], MACRO["width"], MACRO["height"]),
                       T_world_cam=opencv(T_macro).tolist(), T_world_cam_usd=T_macro.tolist(),
                       aim=aim[k].tolist(), grasp_wrist_m=shots.GRASP_WRIST_M.tolist())))
    with open(out, "w") as f:
        for row in frames:
            f.write(json.dumps(row) + "\n")
    meta = dict(frames=len(frames), ticks=n, stride=STRIDE, fps=FPS, look_ahead_s=LOOK_AHEAD_S,
                macro_frames=int(sum(r["macro"]["active"] for r in frames)),
                wide_frames=int(sum(r["main"]["shot"] == "wide" for r in frames)),
                medium_frames=int(sum(r["main"]["shot"] == "medium" for r in frames)),
                camera_y_max=float(eye[:, 1].max()), conventions=dict(
                    K="pixel coordinates, origin at the top-left pixel corner",
                    T_world_cam="camera-to-world, OpenCV axes (x right, y down, z forward)",
                    T_world_cam_usd="camera-to-world, USD axes (x right, y up, looks down -z)"))
    Path(build, "film_plan_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    plan(*sys.argv[1:])
