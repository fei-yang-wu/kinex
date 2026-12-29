"""Fuse a confirmed five-finger grasp into the episode BeliefGraph.

The vision beliefs come from the episode store. The tactile snapshot is the
one the grasp was confirmed with, before the lift: the wrist pose from FK,
per-zone normal forces and centres of pressure. BeliefGraph.observe_contact
fuses the inferred object centre. The harness persists the result.
"""
import numpy as np

from kinex import args, finish
from kinex.lib.belief import BeliefGraph, ObjectBelief, read_episode
from tactile import contact_center

LANDMARKS = (("dex_object", "dex.pick", "obj_xyz"), ("target_pad", "target.place", "target_xyz"))

request = args()
snapshot = request["tactile"]
beliefs = {b["key"]: b["value"] for b in read_episode()["beliefs"]}
graph = BeliefGraph()
for key, belief, field in LANDMARKS:
    graph.add(ObjectBelief(key, beliefs[belief][field], np.diag(beliefs[belief]["cov_diag"])))
trace = lambda: float(sum(np.trace(n.pos_cov_3x3) for n in graph.objects.values()))
before = trace()
center, cov, detail = contact_center(snapshot)
vision = graph["dex_object"].pos_mean.copy()
graph.observe_contact("dex_object", center, cov)
node = graph["dex_object"]
value = {**beliefs["dex.pick"], "obj_xyz": node.pos_mean, "cov_diag": np.diag(node.pos_cov_3x3),
         "vision_xyz": vision, "contact_confirmed": node.contact_confirmed}
finish(dict(time_s=snapshot["time_s"], derived_beliefs={"dex.pick": value},
            contact=dict(contact_confirmed=node.contact_confirmed, object_center_fk=center, contact_cov=cov,
                         contact_time_s=snapshot["time_s"], vision_xyz=vision, fused_xyz=node.pos_mean,
                         cov_trace_after_vision=before, cov_trace_after_tactile=trace(), **detail)))
