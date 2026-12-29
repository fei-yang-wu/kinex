---
name: habit-hardening
description: Match guarded workflows, validate candidate versions in held-out scenes and demote contradicted habits.
---

# Harden a habit

In Kinex exec, import `device` from `kinex`. Read the current state with
`await device("habit").service("inspect")()` and call the other services on this device.

Before planning from scratch, use the `habit` device to `inspect` and `match`
active workflows by domain, tags and available capabilities. Check applicability,
entry code and guards against this scene. Matching never runs code.

After a successful workflow, make its program or library function reusable.
Register a candidate with its entry, capability requirements, explicit guards,
source episode IDs and limitations. Register a new version whenever the workflow
changes. Use `include_candidates` to find it for validation.

Test the exact version in a separate, slightly varied scene. Run through an
authorized exec program, interrupt on surprise, and verify task completion from
observations. Use `record_outcome` for success, surprise or failure. Mark
`held_out` true only for episodes excluded from development. Promote only after
a held-out success for this version.

On contradiction, record the evidence and demote with a specific reason. Inspect
again after a revision conflict. Use the registry revision for lifecycle changes
and the outcomes revision for recording.
