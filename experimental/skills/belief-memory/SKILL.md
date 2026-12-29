---
name: belief-memory
description: Carry measured episode beliefs across steps, reuse transferable priors in new scenes, and retire contradicted assumptions.
---

# Belief memory

In Kinex exec, import `device` from `kinex`. Read the current state with
`await device("belief").service("inspect")()` and call the other services on this device.

For a new episode, call `reset_episode`
with the last episode revision and the new `episode_id`. Query relevant active priors with `query_priors`
by domain and tags. Check `applies_when` against this scene before using a prior.

During execution, use `kinex.lib.belief` in exec for estimation. Return evidence
with `finish`. Use `upsert` for slow-changing estimates with source, confidence,
Unix timestamp, frame for spatial values, and a TTL for perishable evidence.
Invalidate a key or prefix when its evidence becomes unreliable. Keep live
control state in the program. Never edit the JSON files directly.

If a new scene contradicts a prior under its stated conditions, use `demote_prior`
with its ID and the observed contradiction. After the task, use `save_prior` only
for transferable findings. Cite source episodes and state applicability, units,
uncertainty and limitations. Keep scene-specific poses in episode memory.

Pass the affected file's last revision on each write. On conflict, inspect again
and reconcile the evidence before retrying.
