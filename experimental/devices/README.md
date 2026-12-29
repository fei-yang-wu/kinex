# Kinex planning and memory devices

The coding agent proposes a sequence of subgoals. The planner generates local
base motions and can also score supplied 3D paths.
Kinex hosts seven devices in independent processes. Each device owns its
writes, exposes JSON services and shares revisioned snapshots through the
same local workspace. The current execution device issues no robot commands.

| Device | Operations and ownership |
| --- | --- |
| `perception` | Associate successive world-frame detections with a known surface, reject stale or implausible motion and expose confirmed observations. |
| `belief` | Update episode estimates with source, time, confidence and optional expiry. Store transferable priors separately. |
| `task_graph` | Save dependencies, record observed evidence, invalidate changed stages and their descendants. |
| `habit` | Match, register, promote and demote versioned workflows. Promotion requires a reported held-out success for that version outside its source episodes. |
| `geometry` | Maintain a measured volume, a support plane or a planar observation of occupied cells and base pose. |
| `planner` | Generate and compare base maneuvers by nominal duration, or rank supplied 3D paths by length. |
| `execution` | Reserve one segment, cancel it or compare measured position and optional yaw with the prediction. Reject superseded plans. |

## Set up an isolated workspace

From the Kinex checkout, point the installer at an existing project's
`.kinex` directory. Choose an unused ROS domain for an isolated project.
When adding devices to a project, use that project's domain. For example,
an isolated workspace on domain 81 can be provisioned with

```sh
python3 experimental/provision.py /path/to/project/.kinex --domain-id 81 --loaded
```

Omit `--loaded` to leave the profiles inactive. The installer copies the
device hosts, profiles, agent instructions and reusable Python helpers.
It refuses to replace existing device directories or changed skills and
libraries. Installation creates a snapshot of the sources. Use a fresh
workspace when testing a modified device.

Use a prepared Kinex ROS Jazzy Python environment. The agent calls
`await device("belief").service("inspect")()` from an async Kinex exec
program. Each profile describes its service arguments. The
[planning skill](../skills/plan-motion/SKILL.md) gives the sequence and the
[integration test](../tests/devices.test.mjs) contains executable examples.
Use `.kinex/lib` for functions such as estimation and guards. Only the
devices commit persistent state.

## Evidence and limits

For a local planar goal, publish the measured base XY, heading and occupied
depth-cell centers through `geometry.observe_ground`. Call `planner.plan_base`
with the snapshot, ready node, goal XY, goal yaw and adapter limits. Speeds
and settling times are estimated inputs. Zero lateral speed disables side
steps. An adapter can advertise `backward_m_s` for a reverse correction
within one prefix. Zero or absent disables reverse. The planner compares
the direct route with both orders of lateral and longitudinal motion,
including backing up after overshooting. It checks the swept disc for each
leg against occupied cells and caps the first translation or turn. All yaw
values are radians. An empty selection means blocked. A selection with
no command means the measured stance is already within tolerance.

If all ordinary routes are blocked by an existing overlap with the
inflated footprint, the planner can propose `depart`. This is one straight
forward movement at the measured heading. Every initially overlapping
cell must be strictly receding, the base centre must be outside the raw
cell bounds, and the movement must exit every margin within one prefix
without entering any other inflated cell. The rest of the route must
pass the ordinary sweep. The log retains the negative initial margin
as well as the predicted exit clearance. Recheck the actual pose after
the movement. These checks cover the nominal ground path only.

The `ground_returns` scope is for simulation diagnostics. Unseen space is
unresolved, including occlusions and gaps between observations. There is
no free-space, balance, joint or payload guarantee. The footprint must
account for any desired margin. Use `execution.submit` with this explicit
scope, measured XY projected to Z zero and measured heading. Dispatch
only the reserved command. Report the new pose using `execution.observe`,
or cancel the reservation when interrupted. Observe and plan again after
each prefix. The [offline comparison](../../script/agentic_newton/regression/README.md#offline-approach-comparison)
exercises the complete device path without running physics.

The [G1 pilot](../../script/agentic_newton/regression/README.md) uses
`geometry.observe_support` when only a horizontal support estimate is
available. Both planning and reservation require explicit
`scope="support_clearance"` for that scene. A positive margin means the
selected envelope clears the estimated plane throughout the segment.
The check leaves obstacles and unobserved space above the plane unresolved.
The simulator adapter owns the hand motion and supplies measured feedback.

The scene must use one named coordinate frame and increasing timestamps.
Start an episode through belief and use the episode ID as the graph's
`task_id`. Re-observe geometry after each reset. The planner and execution
device check episode, intent, geometry, belief and plan revisions on calls.
They have no continuous monitor or wall-clock freshness guarantee. An
interrupted write may leave a `.json.tmp` file that blocks further writes.
Inspect the owning process and state before recovering it.

For a volume query, a caller supplies the observed volume, obstacles, uncertainty margins,
moving envelope and candidate paths. The envelope is axis-aligned. Space
outside the volume is rejected. The implementation assumes the supplied
interior is observed and free except for the supplied obstacles. It cannot
infer occlusions, reconstruct RGB-D, generate joint trajectories or certify
physical feasibility. A reservation or a small endpoint error cannot prove
a task succeeded. A distinct episode ID alone cannot prove scene diversity.

The standalone agentic_newton evaluator invokes the three memory device
implementations in process. HALO uses their Kinex services in isolated,
simulation-only benchmark workspaces. Keep privileged benchmark information
out of onboard perception, execution and learning.

## Verification

From this checkout after `npm run build`, run

```sh
python3 -m pytest -q experimental/tests
KINEX_PYTHON_PROJECT=/path/to/prepared/.kinex/python npm run test:devices
```

The Python tests use NumPy and pytest. The ROS tests create temporary
workspaces on localhost, use inert robot profiles for the HALO caller and
dispose their own device hosts. Without a prepared project they only check
the generated profiles and mark service tests skipped.
