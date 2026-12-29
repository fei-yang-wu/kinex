# General perception for the moving-target pilot

Start with a narrow question. Can a fresh agent select a destination by
description, then have the devices track it through camera motion, a target
shift and temporary occlusion without a task-specific color threshold?
Keep the [existing no-habit run](async_redirect.md#local-adaptation-during-inference-2026-12-17)
as the reference. The SAM 3 path is opt-in. See the
[seed 0 report](sam3_results.md) for official checkpoint verification,
the first two tasks, and the limits of the device and execution evidence.

## Local setup and trial boundaries

The signed-in user must request access on [facebook/sam3](https://huggingface.co/facebook/sam3).
Use the approved account's local Hugging Face login. Never store tokens in
an experiment. From the Kinex checkout use `python3 experimental/sam3_device.py check`
to check the pinned weight without downloading it. After approval,
`python3 experimental/sam3_device.py prepare` downloads the official weight,
verifies its LFS digest and provisions the Kinex model bundle on local CUDA 0.
Fresh workspaces link to the same model files. Each has its own device process,
sensor archive, episode beliefs and decisions. No habit device is loaded.

Run each command in its own fresh directory, one at a time. The
argument after `--sam3` below is the native task identifier. Omitting the
flag selects the historical palette baseline, which is a separate condition.

```sh
pilot=script/agentic_newton/regression
root=$(mktemp -d "$PWD/logs/device_regression/sam3-XXXXXX")
node "$pilot/fresh_agent.mjs" "$root/moving" --sam3 g1_newton/async-moving-target
python3 "$pilot/audit_fresh.py" "$root/moving"
node "$pilot/fresh_agent.mjs" "$root/clutter" --sam3 g1_newton/locomanip-clutter-pick
python3 "$pilot/audit_fresh.py" "$root/clutter"
```

Both use development seed 0. Check each complete third-person video before
reporting. For cluttered pickup report maximum distractor displacement
separately. The native verdict checks lift, placement and falls and does
not gate on this displacement.

The agent supplies the two noun phrases. The initial searches and stationary
reacquisition use `sam3.detect`. While walking, the perception device
matches a measured chromaticity and size on observed horizontal depth
surfaces. This assumes a distinguishable patch. Duplicate candidates can
force a hold. Belief records the latest sample and velocity in a separate
revision stream, with 0.8 s expiry on the sensor clock. Only confirmed
goal changes replace the planner's reference. The release check requires
recent patch evidence, nearby support, tactile retention and a measured
grasp position close to the commanded seat. It cannot certify stability.
The sensor stream is sampled during actions in stepped simulation.

## What Kinex actually ran

The [paper, Fig. 10a](https://arxiv.org/html/2612.12448v1#S5.F10)
compares interactive agents. The [released catalog][catalog] describes
registered metric depth and a simulator-hosted SAM 3 service whose calls
consume zero simulation time. The two depth conditions share RoboDojo and
asset revisions but use different Kinex-Sim builds. The RGB baseline also
uses a different benchmark revision.

I paired [published outcomes][results] for GPT-6.2 Astra by task, seed and
layout slot within each effort. Each pair of runs covers 42 tasks × 2 layouts.

| Effort | Depth passes | Depth + SAM 3 passes | Both pass | Only depth passes | Only depth + SAM 3 passes | Both fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium | 55/84 | 48/84 | 41 | 14 | 7 | 22 |
| High | 60/84 | 54/84 | 51 | 9 | 3 | 21 |
| Xhigh | 61/84 | 60/84 | 54 | 7 | 6 | 17 |

Availability of a tool changes the code the agent writes. These counts
do not isolate a detector effect or measure wall-clock tracking latency.

### Four examples from the medium runs

* [Bowl stacking, layout 0][bowls] passed. The agent wrote a helper that
  published paired arm targets before one wait, then read both tool poses
  and gripper openings and queried SAM 3 from the head or a wrist. It
  transformed masked surface points at capture time. Of 22 execution results
  returning a SAM 3 camera image, seven printed an empty list of usable 3D
  points. This counts checks, not unique objects or segmentation failures.
  The agent supplied new numeric waypoints between calls.
* [Clothes folding, layout 1][fold] passed. After locating a shirt with
  SAM 3, the agent sampled depth at eight explicitly chosen pixels and
  transformed them to world coordinates. It wrote a two-arm helper and
  supplied separate grasp targets for the two hands. Selecting contact
  points remained the agent's job.
* [Conveyor pickup by image, layout 0][belt] passed with the service available.
  The helper could query the basket handle separately from the basket,
  measure the moving item and inspect wrist views. The [depth run][beltdepth]
  hit the step limit. A handle and a container center serve different actions.
* [Coin deposit, layout 0][coin] hit the step limit. The initial phrase
  query returned no detections. A point prompt recovered a small mask and
  the agent inspected local depth. The [depth run][coindepth] passed.
  Finding a mask alone gives little evidence about insertion alignment.

These are interactive scripts. In the [Code-as-Policy campaign][policy],
workers revise a base program in fresh episodes. Kinex separately runs each
candidate `.kinex/programs/policy.py` without agent calls. It ranks
collision-free passes first, selects the next round's base on practice
seeds and can evaluate the winner on held-out seeds.
The [paper, §5.4](https://arxiv.org/html/2612.12448v1#S5.SS4) reports
3/3 physical YAM layouts each for bowl stacking and bottle standing with
standalone programs. I could not verify SAM 3 use in those two programs.
Borrow the feedback checks. Keep learned programs and habits out of this pilot.

## Smallest implementation

1. **Capture once.** Keep the G1 adapter in Kinex-Sim. Record paired onboard
   RGB, depth, intrinsics, exposure time and camera transform from FK and
   odometry. Its native frame already has metric points. For Kinex camera
   topics reuse [camera_frame and camera_geometry][images] and [timestamped
   transforms][frames]. Convert units once. Keep capture and arrival times
   separate. Exclude simulator object poses and spectator images.
2. **Acquire and reacquire.** The agent supplies a description or selects a
   visible instance. Use the [stock SAM 3 device][sam] for masks. The simulator
   service also returned a 3D point. The stock device takes an image path
   and returns masks, boxes, labels and scores. Join each mask to its own
   depth frame. Use a point prompt or another view on ambiguity. Avoid
   selecting by score alone.
3. **Keep tracking during inference.** Extend [perception][perception] to associate
   instances by reprojection, appearance and depth. A thin mat can be flush
   with the table, so keep tracking its RGB patch or boundary between mask
   refreshes. Geometry estimates the visible support footprint and height.
   Belief owns stable identity, observation time, uncertainty and expiry.
   A missed observation increases uncertainty. An old reply cannot overwrite
   a newer estimate. Request reacquisition on disagreement or loss.
4. **Act on measured changes.** Replan the remaining approach when the
   destination moves beyond tolerance or the path becomes invalid. Compare
   against the dispatched goal. Continue only a still-valid bounded segment.
   Hold when evidence expires. Immediately before release, verify payload
   retention, support under the footprint and measured descent. Verify the
   outcome after opening. Log failures by device, method and input revision.

Reuse [RoboDojo's paired execution checks][stages] and the idea of
[leading a moving target][lead]. Its two-mark helper assumes a fixed
camera and one plane. On G1 transform each observation separately and
test for stops before extrapolating. [RoboCasa's place_down][place] is
a useful single-arm example of checking support before release. Its
robot-specific thresholds require separate calibration.

## First comparison

Replay one new seed-0 onboard capture through the existing color detector
and the proposed mask-initialized tracker on identical frames. Include
camera motion, mat motion and stop, an occlusion and a delayed mask reply.
Use manually marked onboard boundaries and registered depth as a reference
and disclose shared depth error. Report identity switches, missed updates,
world-frame center error, false redirects and capture-to-dispatch latency.
Check that ambiguous or expired evidence prevents release. A changed
appearance is needed before claiming independence from the original palette.

Only then test a fresh agent with no habit or saved policy in Newton.
Keep controller, scoring and task fixed. Measure actual progress toward
the revised goal before the agent replies, alongside placement, drift,
falls and holds. Record third-person video for human review only. Defer
FoundationPose until a measured failure requires rigid orientation beyond
the observed surfaces and grasp features.

[catalog]: https://huggingface.co/datasets/stacx-lab/kinex-traces/blob/b53ffca9473c81b8c3b43edc28cc583185895e57/catalog.json
[results]: https://huggingface.co/datasets/stacx-lab/kinex-traces/resolve/b53ffca9473c81b8c3b43edc28cc583185895e57/site/robodojo/results.json
[bowls]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth-sam3/gpt-6.2-astra/medium/48-stack-bowls/seed0-layout0
[fold]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth-sam3/gpt-6.2-astra/medium/18-fold-clothes/seed0-layout1
[belt]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth-sam3/gpt-6.2-astra/medium/31-pick-from-conveyor-by-image/seed0-layout0
[beltdepth]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth/gpt-6.2-astra/medium/31-pick-from-conveyor-by-image/seed0-layout0
[coin]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth-sam3/gpt-6.2-astra/medium/08-deposit-coin/seed0-layout0
[coindepth]: https://huggingface.co/datasets/stacx-lab/kinex-traces/tree/b53ffca9473c81b8c3b43edc28cc583185895e57/robodojo/depth/gpt-6.2-astra/medium/08-deposit-coin/seed0-layout0
[policy]: ../../../docs/code-as-policy.md
[images]: ../../../packages/core/assets/python/kinex/lib/images.py
[frames]: ../../../packages/core/assets/python/kinex/lib/frames.py
[sam]: ../../../packages/core/assets/builtin/device/sam3/DEVICE.md
[perception]: ../../../experimental/devices/perception.py
[stages]: https://github.com/stacx-lab/kinex-sim/blob/71c8734d546fce49af49eaa50bb87df830ddd2d4/catalog/robots/robodojo/robodojo-arx-x5/configurations/v10/lib/stages.py#L149
[lead]: https://github.com/stacx-lab/kinex-sim/blob/71c8734d546fce49af49eaa50bb87df830ddd2d4/catalog/robots/robodojo/robodojo-arx-x5/configurations/v10/lib/trackmarks.py#L11
[place]: https://github.com/stacx-lab/kinex-sim/blob/71c8734d546fce49af49eaa50bb87df830ddd2d4/catalog/robots/robocasa/robocasa-panda-omron/configurations/v10/lib/kitchen.py#L1669
