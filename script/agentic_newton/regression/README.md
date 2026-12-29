# G1 device regression pilot

See the [perception plan](perception_plan.md) for upstream bimanual examples
and the proposed comparison against the moving-target baseline.

This runs one native, stepped G1 pick-and-place episode at seed 0. Kinex hosts
seven ROS devices in an isolated local workspace. The simulator still owns the
native skill, including walking, hand IK, tactile feedback, lifting and placing.
It pauses before the straight hand slide for a Kinex decision and again before
closing for a measured endpoint check. The socket is a private pipe to the
native simulator process. No hardware driver is loaded.

From the Kinex checkout after the normal build, use a new directory per run.
The default Python project is the prepared sibling Kinex-Sim Jazzy environment
under `.workspaces/halo-door/.kinex/python`. Override it with
`KINEX_PYTHON_PROJECT` as needed.

```sh
node script/agentic_newton/regression/pilot.mjs --check "$(mktemp -d)/check"
mkdir -p logs/device_regression
run="logs/device_regression/pick-place-local-seed0-$(date +%s)"
node script/agentic_newton/regression/pilot.mjs --live "$run"
python3 script/agentic_newton/regression/audit.py "$run"
```

The first command exercises the service boundary using a rejected and an
accepted proposal. The live command needs the local simulator GPU stack.
The controller only sends the RGB-D-derived support height, proposed grasp
slide and measured grasp-pocket positions from forward kinematics. The
support height is the original pick observation, timestamped at dispatch.
The estimated local plane is assumed static. The 25 cm validity radius
bounds the query. The 40 mm vertical margin and 40 mm endpoint tolerance
are pilot settings. A support-only check requires explicit opt-in for
planning and reservation. It cannot establish gripper, body or payload
clearance from clutter. The candidate habit records a successful alignment.
It does not represent a learned pick-and-place policy or held-out reuse.

The offline audit checks that Kinex reserved the commanded segment and
received matching measured feedback, checks the native judge and decodes
the third-person MP4. Only a run with all three forms of evidence counts.
The G1 recorder archives the reset pose and every physics tick at 50 Hz
in `<name>_third_person_trace.npz`. After control ends it renders both views
at 25 fps. The standard G1 pilot uses real time and the moving-target overview
uses 3× playback. The head inset is a replay of camera poses. Keep all
review recordings, the judge and the audit out of the device loop.
Older 6 fps overviews used two camera samples per simulated second and
discarded the transforms. Use each run's metadata to interpret playback.

## Earlier wins

[The case list](../../../experimental/tests/regression_cases.json) preserves
the original task, seed, source artifact, and HALO role for each regression
target. A repeated task is credited within its own experiment. Repeated
video demonstrations are additional comparison points. The case list
contains 57 passes, or 53 distinct task, seed and role combinations.

* The G1 summary contributes five wins. Eight more combinations are from
  earlier native experiments with different development versions. In
  particular, multi-table sorting passed earlier and failed in the later
  six-task summary. Keep that discrepancy visible.
* Vega contributes 23 of 42 benchmark runs. The original RESULT lines
  give the pass flag, clip and seed. Eleven winning rows have truncated
  judge excerpts, which are flagged individually.
* The three HALO showcases contribute 21 passes, including repeated door
  bootstraps. Preserve the source, held-out, transfer, chain and re-aim order.
  Some original tests used privileged simulation state. Such tests belong
  in a separate simulation-only comparison and cannot verify onboard control.

The original source hashes allow a later audit without copying private session
data. The file is a list of prior positive cases. Unrun cases are untested,
and a new win on a different seed cannot compensate for losing an old win.

## Matched control and 57-case regression

Run from the Kinex fork on the local simulator machine. The control uses
the same simulator, skill, judge, seed, recording interval, RTPT steps,
FPS and 8,000-tick limit as the device pilot. Keep the two runs' input
hashes. For a new pair, create the pilot with the command above and record
the hashes before either run. With an existing pilot, verify its saved
hashes before launching the control. The script compares the two records
and decodes their spectator videos before the regression can start.

```sh
set -e
scripts=script/agentic_newton/regression
root="$PWD/logs/device_regression/matched57-$(date +%s)"
mkdir -p "$root/control"
# For a fresh pilot from this checkout, capture the inputs in "$run/inputs.sha256" first.
sha256sum -c "$run/inputs.sha256" > "$root/control/inputs.check"
cp "$run/inputs.sha256" "$root/control/"
record="$PWD/script/agentic_newton/render_showcase_videos.py"
(cd ../kinex-sim && simulators/g1_newton/native.sh "$record" --robot g1 \
  --task g1_newton/pick-place-local --name g1_pick_place_local --seed 0 \
  --out-dir "$root/control" --sample-every 2 --fps 25 --rtpt-steps 1 --max-steps 8000)
python3 "$scripts/campaign.py" "$root" --pilot "$run"
python3 "$scripts/campaign.py" "$root" --suite g1_newton
python3 "$scripts/campaign.py" "$root" --suite vega_wuji
for suite in halo_dex_showcase halo_locomanip_showcase halo_realtime_showcase; do
  node script/halo/regression.mjs "$root" "$suite"
done
python3 "$scripts/report.py" "$root" --verify
```

The native queues use local ROS domains 91 and 92. Run one queue per robot.
They skip verified cases, preserve failed tests, and stop on missing evidence.
Use a new directory for a new study. HALO gets three separate workspaces and
keeps its original source, promotion and reuse order in each. Run the
real-time episodes without competing GPU rendering. Keep the 55 mm
perturbation in the tactile re-aim case. No extra diagnostic seeds are run.

The 13 G1 cases use the original 12,000-tick benchmark ceiling so the longer
two-arm task can finish. Vega uses 8,000 ticks and checks the original demo
clip. Its clearance check uses a plane measured from the original registered
head depth near the calibrated desk height. The proposed straight chord
covers the lowest approaching palm. Native joint interpolation, possible
detours, the second hand and the object manipulation remain under the native
controller. Both native suites use the pilot's 40 mm clearance and FK
endpoint tolerance. Reaching that endpoint establishes alignment only.

HALO reserves a vertical posture change before each task stage. Its estimated
pelvis height assumes level support at the lowest sole, using encoder FK and
base orientation as an IMU proxy. It checks clearance above 0.30 m and rejects
start drift over 40 mm. The stage targets are 0.70 m for normal stance,
0.60 m for the table passage and 0.48 m for sitting, with a 0.18 m endpoint
tolerance. This checks two postures. It cannot verify balance, horizontal
path clearance or the intervening trajectory. The historical door, chair
and push programs still use privileged scene inputs. Those comparisons and
their isolated habit stores are strictly simulation-only diagnostics.

Open `index.html` for the recordings. The `results.json` rows include the
original reference, judge, checked segments, any guard stops, falls and
combined outcome. Pending rows are excluded from the verified count. The
review script never reads video pixels into the controller or learner. Its
`--verify` flag re-decodes the third-person streams to check integrity.

### Habit use and within-episode adaptation

These 57 rows are retention baselines. No row measures a model making
a decision while the robot is moving. Classify by the habit actually
dispatched, separately from what is recorded at the end of a trial.

* 43 cases run no stored habit. These are the native G1 and Vega programs
  and the seven HALO source episodes. They can create candidate records.
* Seven HALO held-out episodes invoke a candidate workflow for validation.
* Seven further HALO episodes invoke an active workflow for transfer,
  chaining or re-aiming.

A separate single-episode pilot uses a fresh coding agent. The G1 adapter
exposes individual manipulation, sensing and locomotion primitives. The
agent selects and revises the sequence. A new isolated inference receives
the task, capabilities, previous intent and accumulated observations from
this episode only. The six-device workspace has no habit host. The input
records, revision history, measured motion and verdict are separate files.
The underlying perception, calibration and low-level skills remain available.

```sh
node script/agentic_newton/regression/fresh_agent.mjs "$(mktemp -d)/check" --check
node script/agentic_newton/regression/fresh_agent.mjs "$root/fresh"
python3 script/agentic_newton/regression/audit_fresh.py "$root/fresh"
```

In the original recorded pilot the planner checked a single grasp slide.
The adapter handled all three walks directly. The current approach path
instead binds the selected pad entity to the subgoal and sends
odometry, occupied head-depth cells and gait limits to the devices.
`planner.plan_base` considers a direct walk and alternative orders of
forward, backward and lateral steps. The adapter tracks a single reserved movement
of up to 0.55 m or 0.80 rad, reports XY and heading error and
requests a new plan from the measured stance. It allows at most 12
prefixes per approach. The 0.82 m offset, contact monitor, skill menu,
search, grasp and placement routines remain programmed. Depth returns
can veto a route but leave unseen space unresolved. Use only in simulation.

The adapter monitors the selected approach at 50 Hz. It brakes inside
8 cm and 0.08 rad, then checks the 0.4 s hold. After entry, brake drift
can reach 10.5 cm while heading stays inside 0.08 rad. The last six
samples must be within 1.2 cm and 0.03 rad of the last pose and the
grasp must remain opposed. A new goal resets that state. A scanning
turn invalidates placement readiness. Two consecutive turns improving
heading by less than 0.035 rad each return control to the agent.
These are approach checks. Newton independently scores the released object.

While walking, head RGB-D is sampled every ten control ticks, then every
five ticks after a possible shift. Two detections at least 15 ticks apart
must agree within 55 mm and differ from the committed center by over 10 cm.
The background model uses a separate socket. Kinex programs are serialized
but a model call holds no program slot. While awaiting a proposal the
adapter can report a finished prefix and reserve the next one. It still
brakes for obstacles, lost contact or a reached stance. Finite motion
budgets apply even if inference is late.

The native camera adapter extracts the colored surface from head RGB-D.
The perception device associates world-frame detections for a single known
surface. It rejects stale samples, planar jumps above 70 cm and height
changes above 8 cm. This assumes one distinctive target and does not solve
multi-object identity. The device hosts run separately. Detection and
Kinex service calls still consume wall time on the stepped simulation path.

On confirmation, the adapter requests an asynchronous strategy review and
cancels the active reservation. The episode program publishes the confirmed
estimate to belief under the same entity key. The graph revision stays fixed.
The planner resolves the destination from belief and checks new depth and
odometry before execution. A live hold vetoes continued movement. An approach
reply cannot restore an obsolete destination. Pending reviews expire at
walk end. A local replan can happen again during a pending review.

The audit distinguishes a local replacement from an agent decision. For
local adaptation during inference it requires confirmed perception,
publication, cancellation, refreshed scene and belief, unchanged intent,
over 10 cm of goal change, a changed command dispatched at the same tick
within the model call, continuous gait and over 5 cm of odometry before
the reply. This measures stepped simulation overlap, not real-time control.
The original judge separately checks task completion.

### Evaluating lateral carrying

See the [moving-pad comparison](moving_pad_stance.md) for the failed approach,
the stance controller changes and the separate same-seed placement trial.

For a fresh moving-pad simulation the recorder also writes
`offline_carry.jsonl` after the action loop finishes. Run
`python3 script/agentic_newton/regression/audit_carry.py "$root/fresh"`
after both spectator recordings finish. It checks that the video frame
counts match and matches each reserved movement to the reported command.
For runs with a native 50 Hz archive it also checks every post-step pelvis
and cylinder position against the independent evaluator log, then measures
both ankle links relative to the initial pelvis heading. Ankle translations
measure the change in stance. They do not establish slip-free foot contact.
The output `carry.json` reports measured pelvis and cylinder displacement
in the initial heading frame of each command, including settling. Positive
rightward and forward values are metres. The maximum absolute yaw excursion
is relative to that command's initial heading. Time offsets refer to the 3×
review recordings. Count a shared boundary sample only once if combining steps.

For a lateral command, run `python3 script/agentic_newton/regression/render_carry_review.py "$root/fresh" REVISION`.
The review uses every archived pose for half-speed playback at 25 fps.
On an older recording it labels the lower source cadence. To render a
real-time extract without annotations, run the command below. Frame indices
refer to the trace, with an exclusive stop. The stage directory recorded
in the trace must remain available.

```sh
../kinex-sim/simulators/g1_newton/native.sh script/agentic_newton/render_third_person.py \
  --trace "$root/fresh/fresh_third_person_trace.npz" --out "$root/clip.mp4" \
  --start 100 --stop 300 --every 1 --fps 50
```

The evaluator counts samples with thumb and finger contact separately from
samples where the simulated cylinder has contact above 0.2 N only with
robot bodies. The latter and the cylinder pose are simulation-only evidence.
Keep them out of prompts, planning, habit storage and self-diagnosis. A
sideways command alone cannot establish displacement or continued carrying.
Final success still uses the original Newton placement judge.

### Offline approach comparison

Run from Kinex with the prepared local ROS environment and the G1 reference bank.
The output directory must be new.

```sh
trace=logs/device_regression/matched57-20261216/fresh-retry/decisions.jsonl
node script/agentic_newton/regression/fresh_agent.mjs "$(mktemp -d)/reference" --reference-replay "$trace"
```

This reuses only the three recorded approach requests and agent choices.
It starts each independently from the logged XY. The archive lacks base
yaw and depth grids, so both controllers start facing the table and use
no obstacles. Feedback comes from the open-loop clip player in an isolated
workspace. No agent inference, physics, policy, habit or new trial is involved.
The comparison includes the historical `walk_to` stop distance of 15 cm and
a 3.5 cm version to match the prefix controller's braking threshold. Their
settling and steering logic differ. `reference.json` reports accumulated
absolute rotation, reference frames at 50 Hz and stance error. It also matches
each logged gait to a revisioned reservation and its feedback. The results
describe nominal motion only. They do not predict actual time, stability,
contact retention, continuous redirection or task success.
