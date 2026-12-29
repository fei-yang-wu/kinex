"""Hardware-readiness guard (workspace AGENTS.md, hardware-readiness rule).

Perception, BeliefGraph updates, the visnav map and Habit loops consume only
onboard RGB-D, camera intrinsics, camera poses from forward kinematics,
odometry, joint proprioception and normal-force tactile. This module

  * builds the onboard view of a robot_state reply from a whitelist, so a
    field the real robot lacks is excluded even if a simulator serves it;
  * rejects any value that carries shear, friction or privileged state
    before it enters a BeliefGraph, the belief store or a Habit input.

Values marked {"sim_only": true} (the offline judge) are evaluation records.
They may be written to summaries, never fed to the loops.
"""
import numpy as np

# Tangential tactile signals (the Inspire RH56DFTP measures none of them).
SHEAR_KEYS = {"ft", "ft_n", "f_t", "ft_xyz", "shear_n"}
SHEAR_WORDS = ("shear", "tangential", "friction", "slip_ratio")
# Privileged simulator state: object poses and identities, maps, evaluators.
PRIVILEGED_KEYS = {"scene_state", "object_pose", "object_poses", "objects_gt", "object_id", "object_ids",
                   "ground_truth", "gt_pose", "true_pose", "true_xyz", "privileged", "floorplan", "floor_plan",
                   "world_map", "judge", "sim_eval", "scene_eval_metrics", "body_q", "contact_pairs",
                   "evaluation_contacts", "mannequins", "static_boxes"}


class HardwareReadinessError(ValueError):
    pass


def violations(value, path=""):
    """Key paths in a nested JSON-like value that carry shear or privileged state."""
    found = []
    if isinstance(value, dict):
        if value.get("sim_only") is True:
            found.append(f"{path or '/'} (sim_only record)")
        for key, item in value.items():
            name = str(key).lower()
            here = f"{path}/{key}"
            if name in SHEAR_KEYS or any(w in name for w in SHEAR_WORDS):
                found.append(f"{here} (shear)")
            elif name in PRIVILEGED_KEYS or name.startswith(("gt_", "privileged_", "sim_only_")):
                found.append(f"{here} (privileged)")
            found.extend(violations(item, here))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(violations(item, path))
    return found


def assert_hardware_ready(value, where="observation"):
    bad = violations(value)
    if bad:
        raise HardwareReadinessError(f"{where} carries signals the real robot lacks: {', '.join(bad)}")
    return value


TACTILE_ZONES = ("thumb", "index", "middle", "ring", "pinky", "palm")


def normal_tactile(robot, state):
    """Normal forces (N) only, in a fixed channel order. g1: six Inspire zones per hand (right, then left
    when present). vega: the 2 x 16 Wuji per-link normal forces."""
    if robot == "g1":
        out = []
        for key in ("tactile", "tactile_left"):
            packet = state.get(key)
            if packet:
                out.extend(float(packet["zones"][z]["normal_N"]) for z in TACTILE_ZONES)
        return np.asarray(out, float)
    if robot == "vega":
        packet = state.get("tactile") or {}
        return np.asarray(packet.get("normal_N", np.zeros((2, 16))), float).ravel()
    raise ValueError(f"unknown robot {robot}")


def _tactile_view(packet):
    """An Inspire packet with normal force, centres of pressure, digit state and the FK wrist pose only."""
    if packet is None:
        return None
    zones = {z: {"normal_N": float(v["normal_N"]), "cop_wrist_m": v.get("cop_wrist_m"), "active": bool(v["active"])}
             for z, v in packet["zones"].items()}
    digits = {d: {k: v[k] for k in ("q_rad", "target_rad", "stall_error_rad", "status") if k in v}
              for d, v in packet.get("digits", {}).items()}
    return {"time_s": packet.get("time_s"), "frame": packet.get("frame"), "side": packet.get("side"),
            "wrist_pose": packet.get("wrist_pose"), "zones": zones, "digits": digits,
            "opposed_contact": bool(packet.get("opposed_contact", False))}


def onboard_observation(robot, state):
    """The whitelisted onboard part of a robot_state reply; everything else is dropped, then checked."""
    keep = {k: state[k] for k in ("time_s", "joints", "position_rad", "velocity_rad_s", "targets_rad", "phase",
                                  "generation", "stopped", "cameras", "hand_joints", "hand_joints_rad",
                                  "hand_targets_rad") if k in state}
    if robot == "g1":
        if "pelvis" in state:
            keep["pelvis"] = {"position_m": list(state["pelvis"]["position_m"]),
                              "orientation_xyzw": list(state["pelvis"]["orientation_xyzw"])}
        for key in ("tactile", "tactile_left"):
            if state.get(key):
                keep[key] = _tactile_view(state[key])
    elif robot == "vega":
        packet = state.get("tactile") or {}
        keep["tactile"] = {"channels": packet.get("channels"), "unit": "N",
                           "normal_N": np.asarray(packet.get("normal_N", np.zeros((2, 16))), float).tolist()}
    else:
        raise ValueError(f"unknown robot {robot}")
    return assert_hardware_ready(keep, f"{robot}/robot_state")
