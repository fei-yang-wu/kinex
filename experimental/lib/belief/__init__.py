"""Read episode beliefs and priors, and fuse pose, contact, physics and hinge estimates.

BeliefGraph and ObjectBelief are in-memory NumPy estimators. Add an ObjectBelief(id,
pos_mean, pos_cov_3x3) to a graph, then predict(dt) and observe_visual(id, xyz, cov, t).
Use metres and scalar-last xyzw quaternions in one common frame, matching Kinex poses
and ROS/tf2. See graph for motion covariance and occlusion. Return evidence with finish
and persist it with the belief device.
"""
import json
import os
import time
from pathlib import Path

from .graph import BeliefEdge, DispatchedGoalSnapshot, EntityBelief
from .graph import BeliefGraph, ObjectBelief, capsule_occlusion, stereo_motion_covariance


def _read(name, field):
    workspace = os.environ.get("KINEX_WORKSPACE")
    if not workspace:
        raise RuntimeError("read belief memory inside exec with KINEX_WORKSPACE set")
    file = Path(workspace) / "belief" / name
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"revision": 0, field: []}
    if (not isinstance(state, dict) or type(state.get("revision")) is not int
            or state["revision"] < 0 or not isinstance(state.get(field), list)):
        raise ValueError(f"invalid belief store: {file}")
    return state


def read_episode():
    """Return {revision, beliefs} from episode.json, omitting expired estimates (Unix seconds)."""
    state = _read("episode.json", "beliefs")
    now = time.time()
    state["beliefs"] = [b for b in state["beliefs"] if "ttl_s" not in b or now < b["stamp_s"] + b["ttl_s"]]
    return state


def read_priors(*, domain=None, tags=(), status="active"):
    """Return {revision, priors} matching the domain, all tags and status (active or demoted)."""
    if status not in ("active", "demoted"):
        raise ValueError("status must be active or demoted")
    state = _read("priors.json", "priors")
    required = set(tags)
    state["priors"] = [p for p in state["priors"] if p["status"] == status
                       and (domain is None or p["domain"] == domain) and required.issubset(p["tags"])]
    return state
