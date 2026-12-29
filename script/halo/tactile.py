"""Inspire RH56DFTP tactile helpers: grasp check, stall-side diagnosis and
the contact estimate of the grasped object's centre.

Inputs are the `tactile` snapshot from `g1/robot_state` or a stage result:
per-zone normal force and wrist-frame centre of pressure, per-digit joint
angle, target and stall error, and the right wrist pose from forward
kinematics. These exist on the real hand. No shear, friction ratio or
simulator object pose is read here.
"""
import numpy as np
from kinex.lib.habit import InnovationMonitor, run_guarded

FINGERS = ("index", "middle", "ring", "pinky")
CLOSING = ("pinky", "ring", "middle", "index", "thumb_pitch")
# Hand calibration: the grasp centre of a side grasp in the right
# wrist_yaw_link frame, and its 1-sigma uncertainty along the wrist axes
# (x along the palm, y across the aperture, z along the finger axis).
GRASP_WRIST_M = np.array([.21, .062, 0.])
SIGMA_WRIST_M = np.array([.012, .008, .015])
# Contact innovation: [1 - opposed contact, 1 - any closing digit stalled].
# Both are 0 for a confirmed grasp; 0.2 is the confidence of each indicator.
CONTACT = InnovationMonitor(np.zeros(2), np.diag([.2**2, .2**2]), 1.)


def stalled(snapshot):
    return [d for d in CLOSING if snapshot["digits"][d]["status"] == "stalled_contact"]


def contact_residual(snapshot):
    return [0. if snapshot["opposed_contact"] else 1., 0. if stalled(snapshot) else 1.]


def contact_guard(snapshot):
    """run_guarded record of the contact innovation, with m2 and tau2."""
    residual = contact_residual(snapshot)
    guard = run_guarded(lambda _: (True, residual), CONTACT.check, max_steps=1)
    m2 = float(np.sum(np.square(residual)) / .2**2)
    guard.update(m2=m2, tau2=CONTACT.threshold**2, measured=residual)
    return guard


def diagnose(snapshot):
    """Where did the hand meet the object? Digits that stalled touched it;
    digits that closed empty did not. The palm and finger centres of
    pressure, if any, give the side in the wrist frame."""
    zones, digits = snapshot["zones"], snapshot["digits"]
    empty = [d for d in CLOSING if digits[d]["status"] == "empty_closed"]
    blocked = stalled(snapshot)
    active = [z for z, v in zones.items() if v["active"]]
    loaded = [np.asarray(zones[z]["cop_wrist_m"]) for z in active]
    if not active:
        side = "none: every closing digit met air"
    elif "thumb" in active and not set(active) & set(FINGERS):
        side = "thumb only: object beyond the finger side"
    elif set(active) & set(FINGERS) and "thumb" not in active:
        side = "fingers only: object beyond the thumb side"
    else:
        side = "partial: " + "+".join(active)
    lateral = None if not loaded else float(np.mean([c[1] for c in loaded]) - GRASP_WRIST_M[1])
    return {"empty_closed": empty, "stalled_contact": blocked, "active_zones": active, "side": side,
            "lateral_from_grasp_m": lateral}


def wrist(snapshot):
    pose = snapshot["wrist_pose"]
    x, y, z, w = pose["orientation_xyzw"]
    rotation = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                         [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                         [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
    return np.asarray(pose["position_m"]), rotation


def contact_center(snapshot):
    """Object centre from wrist FK and the grasp: the midpoint between the
    thumb and finger centres of pressure across the aperture and along the
    palm, the nominal grasp along the finger axis. Falls back to the nominal
    grasp offset when either side has no pressure centre."""
    zones = snapshot["zones"]
    force = sum(zones[f]["normal_N"] for f in FINGERS)
    thumb = zones["thumb"]["cop_wrist_m"]
    if thumb is not None and force > 1e-6:
        fingers = sum(zones[f]["normal_N"] * np.asarray(zones[f]["cop_wrist_m"]) for f in FINGERS
                      if zones[f]["cop_wrist_m"] is not None) / force
        mid = (np.asarray(thumb) + fingers) / 2
        local, source = np.array([(GRASP_WRIST_M[0] + mid[0]) / 2, mid[1], GRASP_WRIST_M[2]]), "cop_midpoint"
    else:
        local, source = GRASP_WRIST_M.copy(), "nominal_grasp"
    origin, rotation = wrist(snapshot)
    cov = rotation @ np.diag(SIGMA_WRIST_M**2) @ rotation.T
    return origin + rotation @ local, (cov + cov.T) / 2, {"center_wrist_m": local.tolist(), "source": source}
