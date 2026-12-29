# G1 moving pad with a fresh agent and a planner

**Newton pass, 1/1.** The robot lifted the cylinder, sidestepped with it and released it upright on the moved pad in 127.96 simulated seconds. No falls, holds or adapter errors were reported. The cylinder drifted 0.51 mm during the last second. The agent changed its goal between walks.

This single development episode is separate from the [57 retention baselines](matched57.md). Local Newton simulation on MEL06271D, seed 0, 2026-12-17 UTC. Both planner trials used the same frozen model, instructions, five-device list, scene seed and 12,000-tick limit. They share no habit or cross-episode priors. The earlier successful [skill-only trial](matched57.md#fresh-agent-pilot-outside-the-57) delegated walking to the native controller.

## What failed

[Previous run](../../../logs/device_regression/newton-moving-pad-planner-seed0-20261216-depart/carry.json) `fresh-1797467920532` lifted the cylinder and kept holding it until the time limit. The agent could choose placement in 0 of 10 decisions.

* The new approach point was 49.2 cm to the right and 7.4 cm behind in the table frame. A 5 cm cutoff removed the lateral alternative. The planner committed 30 turns among 36 movements. One later right sidestep moved the pelvis 19.7 cm.
* Plan 31 entered the 8 cm and 0.08 rad stance window at ticks 9119–9150. The adapter checked readiness after braking. By then it was 9.38 cm away and continued planning.

The older HSAH A3 experiment used MuJoCo, a different tracker, a 14–18 cm perturbation and a tighter final scoring criterion. See the sibling Agentic checkout at `g1eval/scenarios/a3_perturbed_pick.py` (stance control, Transport and Align), `g1sensorimotor/planner/replan_executive.py` (rebuilding the remaining plan after a pad shift) and `docs/experiments/2026-12-06-c36-hardware-envelope-a6-a3.md` (3/3). It drove lateral velocity continuously, kept the load near the body, used distinct stance entry and exit thresholds, and waited for stable alignment before descent.

## What changed

The [base planner](../../../experimental/devices/planner.py) considers a short advertised backward correction either side of a lateral step. It checks the swept base footprint against observed ground returns. The Newton adapter monitors the committed stand-off at 50 Hz and brakes on entry. During the hold it checks grip, heading, drift and quiet motion. Two ineffective turns return control to the agent. A moving scan invalidates readiness. A different pad must pass the original entry bound. See the [protocol](README.md#habit-use-and-within-episode-adaptation) for tolerances and limits.

[Offline comparison](../../../logs/device_regression/newton-moving-pad-planner-seed0-20261216-depart/review-50hz/offline-comparison.json) on 36 earlier snapshots changed the selected route on eight. Plan 7 gained a lateral route with a backward correction, reducing the nominal estimate from 10.13 to 3.69 s. The stance monitor accepted the recorded settling samples on plan 31. These checks cannot predict how changed actions would play out in physics.

## The new episode

[Full review at 3×](../../../logs/device_regression/newton-moving-pad-stance-seed0-20261216/fresh_clean.mp4) · [50 fps excerpts at 1×](../../../logs/device_regression/newton-moving-pad-stance-seed0-20261216/sidestep-and-placement.mp4) · [Agent audit](../../../logs/device_regression/newton-moving-pad-stance-seed0-20261216/audit.json) · [Movement and judge](../../../logs/device_regression/newton-moving-pad-stance-seed0-20261216/carry.json)

In `fresh-1797470322736` the agent inspected, picked, found the pad and approached its first measurement. When the next observation differed by 30 cm, the agent requested another look instead of immediately placing. The third measurement put the pad 52 cm from the first. The agent chose the new approach. After the sidestep a fourth measurement agreed within 2 mm and the agent selected placement.

The planner compared a turn–walk–turn route (9.17 nominal seconds) with a right step (2.03). It issued the right step. Including settling, ticks 5055–5191 span 2.72 s. The pelvis moved 46.15 cm right, the ankle links 43.84 and 44.23 cm, and the cylinder 47.16 cm relative to the initial heading. Peak heading change was 6.84°. All 137 sampled states showed opposed contacts and a cylinder supported only by robot bodies. This is 50 Hz sampled evidence. The adapter began braking 7.62 cm from the approach goal and settled at 3.02 cm.

The final approach, lowering, release and retreat still use the supplied native placement skill. The measured pad shift was 52.42 cm. The terminal error of 6.99 cm is outside A3's 6 cm centering requirement. The [offline review](../../../logs/device_regression/newton-moving-pad-stance-seed0-20261216/placement_review.json) found only 3.6 mm of XY error in the last pad estimate. The cylinder was briefly within 1 cm of center during lowering, then 5.71 cm away at the end of lowering and 6.97 cm away at the end of release. For tighter centering, investigate final hand tracking and release using onboard feedback. These simulator measurements are exclusively for evaluation.

The first approach ended 51 ticks (1.509 wall seconds) after the only changed detection. The trigger required two consistent readings. No model request fired during motion. Even the shortest of eight model calls took 4.164 wall seconds. The adapter could still brake at 50 Hz. Five base commands included one turn. The planner recovered from an initial departure deviation using fresh odometry.

There was no spectral steering change. The new approach was only 3.7 cm behind and settled inside 8 cm, so it required neither reverse execution nor the extended exit threshold. Hand materials and review rendering also changed. One episode establishes feasibility. It cannot identify a single causal change, estimate reliability or establish hardware performance.

## Recheck the recorded episode

From Kinex, with the run directory and its original stage available locally, run the following. The two audits use the original Newton verdict and decode both third-person recordings. The optional highlight includes cuts between recorded time intervals and changes only the camera.

```sh
run=logs/device_regression/newton-moving-pad-stance-seed0-20261216
sha256sum --check --quiet "$run.inputs.sha256"
python3 script/agentic_newton/regression/audit_fresh.py "$run"
python3 script/agentic_newton/regression/audit_carry.py "$run"
python3 "$run/placement_review.py"
```
