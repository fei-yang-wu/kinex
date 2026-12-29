# Can the agent revise a destination while the loaded G1 keeps walking?

Two single-seed Newton tests on MEL06271D, December 17, 2026 UTC. Both used the same fresh gpt-6.3-astra protocol as the [earlier placement](moving_pad_stance.md), with no habit or prior store. The 0.82 m stand-off gives the planner more of the final approach than the previous 1.2 m. Both runs used separate inference and control sockets, a faster onboard detection cadence and cancellation without the required standing interval. The model still chose a specific observed pad revision. The device could not retarget on its own.

[First video](../../../logs/device_regression/newton-async-redirect-20261216/fresh_clean.mp4) · [Second video](../../../logs/device_regression/newton-async-redirect-20261216-stride/fresh_clean.mp4) · [Second audit](../../../logs/device_regression/newton-async-redirect-20261216-stride/audit.json)

* In `fresh-1797472261649` the model request fired at tick 4948, four ticks before braking. The 4.387 s reply arrived after settling. A separate foreground decision chose the updated approach. The robot released off target, 91.4 cm from center.
* In `fresh-1797473315900` the model selected pad 4 instead of 1 during a 5.947 s call. Plan 5 ended and plan 6 started during inference. The adapter cancelled 6, committed the new intent and dispatched plan 7 at tick 5301. The revised goal moved 52.33 cm. No standing phase appeared before 5 cm of redirected travel. Wall time still elapsed in synchronous sensing and device calls. This was stepped simulation.
* Twenty odometry samples spanned 4.703 cm of net pelvis motion during inference. The strict threshold was over 5 cm. Maximum horizontal ankle excursions were 9.1 and 6.8 mm. The active phases were a short right motion followed by the old idle-based turn. A shorter forward stride was enabled on detected motion in trial two, but the overlapping commands were lateral and turning. The stride change cannot explain this handoff.
* After the update, the pelvis moved 54.54 cm right and the cylinder moved 51.77 cm right, with opposed contacts and carrying in 163/163 sampled states. The agent chose another local inspection after reaching the new stand-off. That scan lost the pad, and the subsequent search timed out without release at 12,000 ticks. Both trials had zero falls. Neither met the continuous-walking or placement criterion.

## Subsequent controller work

These rollouts predate the BONES-SEED turn changes, continuation across normal intermediate forward reservations, and nonblocking expiry of late model replies. The updated fresh adapter uses the active section of `idle_turn_270_001_A067` or its mirrored counterpart and applies measured heading corrections. Forward reservations can steer up to 0.20 rad with extra clearance. Repeated commands on the same clip keep its frame. Large turns, braking, contact checks and reservation validation remain distinct.

The [open-loop comparison](../../../logs/device_regression/newton-async-redirect-20261216-stride/reference-test.json) tested the same three waypoints over 1.32 m. Controller ticks decreased from 194 to 150 and ticks with less than 1 mm of horizontal motion decreased from 34 to 3. The 45-degree turn used 127 ticks versus 90–91 and reached 2.4 cm of peak pelvis drift versus 2 mm. Both directions used visible leg articulation. Reference kinematics cannot establish contact quality, release success or actual tracking.

The adjacent input manifests identify the controller snapshots. The second run folder retains the tested adapter, planner and harness files. The first folder's source directory retains its two differing adapter files. Use the offline audits from the [protocol](README.md) with the original recordings. Keep all third-person and evaluation evidence outside inference and control.

## Follow-up with in-place stepping and signed lateral steering

[Normal-speed excerpts](../../../logs/device_regression/newton-side-steer-20261216/side-50fps.mp4) · [Full 3× episode](../../../logs/device_regression/newton-side-steer-20261216/fresh_clean.mp4) · [Motion audit](../../../logs/device_regression/newton-side-steer-20261216/carry.json)

The single additional fresh episode `fresh-1797477542256` on development seed 0 used the new turns and forward gait continuation, with no habit, prior store or change to scoring. The lateral command preserved the short walking cycle's alternating knee lifts, reduced fore-aft ankle swing, removed forward travel and supplied up to 0.16 m/s of signed lateral velocity. This is an experimental failure case.

- In reference playback a 50 cm right command travelled 46.6 cm. The first Newton command moved only 5.3 cm. Across 5,839 right-gait frames, signed ankle spacing projected on the pelvis left axis stayed positive, with a minimum of 8.5 cm. The previous run's loaded right step crossed for 32 of 163 samples. The new robot repeatedly lifted and replanted its feet near the same locations. The cumulative right-gait time was 116.78 simulated seconds. Of 23 commands, 22 deviated and the last was cancelled after contact loss. The cylinder dropped. Placement failed with no robot fall.
- During the 5.366 s model call the pelvis moved 13.2 cm. The agent selected pad 6, changing the target by 52.3 cm. The planner replaced the active forward command with a turn at tick 2734. A stand hold intervened before 5 cm of redirected travel, so the continuous handoff check still failed.
- In `kinex_sim_g1_newton/tracker.py`, the encoder sees the lateral displacement relative to the first of ten frames. At 50 Hz, 0.16 m/s contributes at most 2.88 cm over that window. The lateral command does not explicitly place the swing foot. The mismatch with the in-place leg demonstration is a hypothesis for the lost travel. A recorded step-together motion and a stop on repeated translational deviations are promising next checks. No second live test was run.

The adjacent `newton-side-steer-20261216-review` folder contains the offline reference and ankle checks. Use the original captured transforms and `feet.py` for foot spacing. The two review excerpts cover trace frames [2670, 2920) and [8650, 8782) from a fixed camera.

## Step-together gait under load, 2026-12-17

[Unloaded comparison](../../../logs/device_regression/newton-isolated-side-20261216/tuned.mp4) · [Loaded motion at 50 Hz](../../../logs/device_regression/newton-step-20261217-restart/side-50fps.mp4) · [Release at 50 Hz](../../../logs/device_regression/newton-step-20261217-restart/release-50fps.mp4) · [Full 3× overview](../../../logs/device_regression/newton-step-20261217-restart/fresh_clean.mp4)

Kinex-Sim's G1 Newton adapter now uses a mirrored 64-tick cycle derived from
C25 A3 lower-body motion. The tracker sees additional flexion on the leading
leg. The upper body remains available for carrying. The motion reference is
fixed across episodes. No old task observations or action sequences go to
the agent. See Kinex-Sim simulators/g1_newton/SIDESTEP.md for provenance.

For the isolated 50 cm right command on seed 0, the previous uniform 0.42
flexion gain gave 1.69/1.12 cm left/right peak clearance and 48.9 cm travel.
Using 0.99 leading and 0.68 trailing produced 2.05/2.04 cm and 44.4 cm
after 0.8 s settling. All eight swings over 1 cm peaked above 1.5 cm. This
measures peak symmetry only. Leftward travel has a mirror test only.

One fresh moving-target episode completed on seed 0, fresh-1797518671678.
The earlier process fresh-1797518502591 ended with SIGTERM before recording
a verdict or video. Exclude that partial attempt. The restart retained the
same policy and task and added atomic 500-frame spectator checkpoints.
The agent had no habit or prior store. The approach used eight planned
prefixes. An asynchronous revision requested at tick 2700 expired at 2758.
The 7.911 s inference completed 2.198 s after walk end. The following
decision used pad revision 6, a separate approach between walks.

For the two rightward prefixes, use offline_carry.jsonl rows [2758:2952]
(zero based, shared boundary counted once) and the matching transforms
at indices [2759:2953]. Project onto the first pelvis heading. The pelvis
moved 55.4 cm right and 12.1 cm backward. Clearance peaked at 1.59/1.43 cm
with 26/15 samples above 1 cm. Ankle separation stayed above 16.9 cm,
and simulated carrying and opposed contact both held for 194/194 samples.
Revision 6 deviated, 7 reached, 8 deviated during the turn and 9 reached.
The planner corrected the approach. The gait still has appreciable drift.

The cylinder tipped late in release on the pad. Its upright cosine went
from approximately 1 at frame 4040 to 0.84 at 4083 and near zero by 4100.
The final upright gate requires >0.95. The video does not identify which
contact destabilized it. Keep release stability and redirect timing separate
from lateral motion. Use the same judge, retain the expired decision in
the audit and inspect first-person grip signals before changing release.

The completed audit verified 4,371 physics steps, zero falls, disabled habit,
no in-motion replacement and a released cylinder on the pad with 9.62 cm
center error, 3.94 mm final-second drift and 0.00054 upright cosine.

## Local adaptation during inference, 2026-12-17

[Annotated 0.25× replay](../../../logs/device_regression/newton-perception-20261217/replan-review.mp4) · [Native 50 Hz](../../../logs/device_regression/newton-perception-20261217/redirect-50fps.mp4) · [Release](../../../logs/device_regression/newton-perception-20261217/release-50fps.mp4) · [Full 3× episode](../../../logs/device_regression/newton-perception-20261217/fresh_clean.mp4)

One fresh seed 0 Newton episode, fresh-1797520762503, used gpt-6.3-astra
without habit, cross-episode priors or added model delay. The preceding
five-device episode expired its redirect. The current six-device pilot keeps
agent reviews separate from local tracking. Both the architecture and the
model timing changed. This is a demonstration of overlap, not a controlled
estimate of success rates.

* The head RGB-D detector in Kinex-Sim supplied five changed measurements
  starting at tick 2636. Perception confirmed the final pair at tick 2696.
  The same-entity assumption relies on one distinct teal pad. This tracker
  does not establish general visual identity, velocity or object permanence.
* The adapter requested a strategy review. It cancelled the forward reservation
  for plan 5, then published detection 6 to belief under entity.destination.
  Belief revision went from 6 to 7, geometry from 5 to 6 and task graph intent
  stayed at 7. Planner.plan_base chose lateral_first and execution reserved
  the rightward prefix of plan 6. The target stand-off moved 52.34 cm.
* The confirmed detection preceded command dispatch by 189 ms. The 5265 ms
  external agent call started 50 ms after confirmation. Dispatch happened
  139 ms into the call and 5126 ms before its end. These wall times include
  process overhead. Simulation advances only when the stepper runs.
* The last logged sample before reply was tick 2730. Odometry recorded
  11.35 cm net travel and 11.18 cm progress toward the new command. The
  phase archive changes from forward to right with no stand between.
  The concurrent agent chose to keep approaching. Its answer did not
  authorize, generate or retroactively commit the switch.
* Execution.observe reported a 13.74 cm endpoint error on plan 6. A second
  right prefix reached tolerance. Across both, the simulator recorded
  178/178 carried samples with no ankle crossing and 54.39 cm rightward
  travel. Subsequent corrections included forward, reverse and turning.
  The agent requested another pad inspection and approach before placing.
  The release controller was unchanged.

Reproduce the audit by running audit_fresh.py and audit_carry.py on
logs/device_regression/newton-perception-20261217. The run directory
contains a local source snapshot and checksums. The held-reply contract
test is test_track_replans_before_agent_reply in Kinex-Sim. The negative
audit tests reject travel in the wrong direction, movement after reply
and an intervening hold. Recheck these independently of final placement.

Strict Newton placement passed 1/1 with zero falls, 5.97 cm center error,
upright cosine 0.99675 and 9.74 mm final-second drift against the 10 mm
limit. The cylinder visibly rocks. This single success does not establish
release reliability. The unchanged agent intent and the independently
verified local replacement are the evidence for architectural progress.
