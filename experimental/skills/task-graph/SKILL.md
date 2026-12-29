---
name: task-graph
description: Plan dependent stages, track physical evidence and revisit affected branches when observations change.
---

# Task graph

In Kinex exec, import `device` from `kinex`. Read the current state with
`await device("task_graph").service("inspect")()` and call the other services on this device.

Save a small DAG with stable IDs,
dependencies, checkable preconditions, invariants to maintain throughout each
stage, and a concrete expected observation for success. Reference a habit only
when its assumptions apply.

Choose from `ready_nodes`. Check preconditions and invariants in the current
scene before marking a stage running. A dependency-ready node can still have a
physical blocker. Record that blocker in its note.

Advance with `record_evidence` only after observing the physical result. Include
measurements, units, frames or an evidence path. A command receipt or elapsed
time alone cannot establish completion.

When an observation or belief changes, invalidate the affected node or use a
specific precondition substring. Inspect the stale branch, recheck conditions,
and move nodes back to pending as appropriate. Keep unaffected work intact.
Use the latest revision for every write and reconcile after conflicts.
