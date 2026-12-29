---
name: plan-motion
description: Check proposed motion paths against observed geometry, reserve a single segment for review and compare measured feedback. This device cannot actuate a robot.
---

# Check a motion proposal

Propose a short sequence of subgoals with observable completion criteria.
Use the task graph to represent dependencies. Revise the sequence when the
scene changes or every available path is blocked.

Use `from kinex import device` in an async exec program. Read each device's
operations before calling it. Every write needs its most recent revision.

1. Start a new episode with `belief.reset_episode` and save the graph using
   the same identifier for `task_id`. Preserve active priors and remeasure poses.
2. Publish only a fully observed region through `geometry.observe`. Use one
   coordinate frame in metres, an increasing observation timestamp in seconds
   and named obstacle boxes. Use the same names for entities in belief.
   Treat unobserved space inside the region as blocked. If the observations
   cannot support conservative bounds, request a new view and stop here.
3. Fetch `token = await device("planner").service("snapshot")()`. Propose
   alternative waypoint lists with the same measured start and intended end.
   Bound the moving robot part, payload, rotation and uncertainty together
   in one conservative XYZ half-extent. Call `planner.plan` with the token's
   context and plan revision. Report collisions and unknown space for each
   rejected path. If none is feasible, change the proposal or gather evidence.
4. For a dry run, `execution.submit` reserves just the first segment. It issues
   no motion. Cancel the reservation after review. If independent measured
   feedback is available, `execution.observe` reports endpoint error in metres.
   Never pass the planned endpoint back as a measurement.
5. On deviation or stale state, re-observe and replan. Verify the subgoal's
   physical result independently before calling `task_graph.record_evidence`.

A feasible path passes a translational box sweep only. Reachability, balance,
grasp stability and dynamic obstacles still require separate checks.
