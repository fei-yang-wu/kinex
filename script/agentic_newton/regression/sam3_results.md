# SAM 3 with a fresh Kinex agent in G1 Newton

## Protocol

On 2026-12-17, on MEL06271D, the official [facebook/sam3 checkpoint](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7)
passed the pinned SHA-256 check (`9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`).
The local CUDA device returned one text-prompt mask and three point-prompt proposals
in an isolated device test. The [setup and launch commands](perception_plan.md#local-setup-and-trial-boundaries)
use separate working directories for each run.

Both tasks use development seed 0. Each attempt starts a fresh workspace, an empty belief store
and no habit device. A frozen `gpt-6.3-astra` instance receives only that episode's observations
and previous decisions. It chooses the next subgoal from a fixed menu and supplies the
two noun phrases. The simulator adapter still provides the grasp, walk and place primitives.
The planner evaluates base motion. It does not synthesize the manipulation trajectory.

`sam3.detect` acquires or reacquires the item and destination from head RGB. During walking,
`perception.localize` tracks the observed patch with its measured color and extent on
RGB-D surfaces, using onboard camera transforms. This assumes the patch remains distinctive.
The belief and planner devices can publish and act on the new location while the agent is
deliberating. These are stepped simulations. Inference timings use wall time and motion
ticks use a 50 Hz simulation clock.

## Moving target

The earlier [fixed-color run](async_redirect.md#local-adaptation-during-inference-2026-12-17)
completed placement on this seed. It establishes a reference for the task. Here the perception
path and release criteria changed together, so these trials cannot isolate the effect of SAM 3.

| Attempt | Confirmed tick | Goal shift | Time from dispatch to agent reply | Progress toward new command before reply |
| --- | ---: | ---: | ---: | ---: |
| `fresh-1797537402298` | 2698 | 52.30 cm | 4.337 s | 11.36 cm |
| `fresh-1797538404687` | 2696 | 52.36 cm | 4.547 s | 11.37 cm |

In both runs `planner.plan_base` replaced forward plan 5 with rightward plan 6
(`lateral_first`) at the confirmation tick. Belief advanced to revision 7.
Agent intent stayed at revision 7 and the reply continued the approach.
The robot carried the cylinder throughout the first rightward command in each run.
Both native verdicts were failures.

1. On the first attempt the track expired at tick 2988 and execution held at 3008.
   The Kinex-Sim head camera preprocessing discarded the narrow mat when depth
   segmentation separated it from the table. Associating adjacent, nearly coplanar
   patches with broad support recovered the two missed frames at ticks 2958 and 2988.
   Replaying the same 72 destination samples gave 66 matches, up from 64, with the
   other 70 unchanged.
2. The retry reached placement. The last destination sample before lowering was at
   tick 3161. The adapter checked the held object's orientation during placement but
   did not refresh that destination for another 2498 ticks (49.96 simulation seconds).
   At tick 5659 the pad was clipped at the bottom of the head view. The release
   check could not confirm footprint containment, and `geometry.support_under` had
   zero points in the support ring. Opposing contact was present and the hand pocket
   error was 2.59 cm, below the 5.5 cm limit. The guard kept the hand closed.
   A missing observation does not establish that physical support was absent.

The original renderer stopped after the retry's pass-one verdict. The full native
metrics JSON was unavailable. The recovery audit uses the saved pass-one failure,
motion events, and independent evaluator telemetry. Peak cylinder lift was 8.21 cm.
The base remained above 0.719 m with tilt below 12.1 degrees, clear of both fall
thresholds. The video uses the recorded poses, including the last pose. No extra
physics or inference was run for recovery.

### Why another camera could help

Project the commanded center using the stored onboard pose at the release check
and the fixed torso extrinsics in Kinex-Sim. The center projects to row 487.5 in
a 400-row head image, versus row 215.9 in a 240-row chest image. Of 8,640
points sampled on the nominal support ring (24 radii, 360 angles), 0 project
into the head image and 6,737 project into the chest image. This is a field-of-view
calculation. The chest camera did not capture a depth image here and the hand
may occlude it. The next test should retain the release guard, track the destination
during lowering, and check measured chest RGB-D coverage before opening.

## Cluttered pickup

The target was the orange cylinder. Report maximum distractor displacement
separately because it does not gate the native placement verdict.

1. In `fresh-1797538026458`, SAM 3 found the orange cylinder. The Kinex-Sim
   `masked_object` fit used a 1,444-pixel merged depth cluster even though only
   672 pixels matched the mask. The pick routine reported retention. The native
   evaluator recorded no target lift, 41.95 cm of distractor movement and no fall.
   This does not identify which object was held. At tick 1745 `planner.plan_base`
   rejected all candidates near the table and execution held at tick 1765.
   Refitting only the depth pixels inside the mask moved the estimated grasp by
   26.86 cm and reduced the fitted height from 17.92 cm to 12.05 cm. The planner
   can now consider a backward departure when that gait is available and it
   increases clearance from an existing obstruction.
2. In `fresh-1797539648275` the agent again requested “orange cylinder” and
   “teal mat”. The native judge confirmed target lift. Distractor movement fell
   to 0.404 mm. No fall or placement occurred. The new grasp also changed the
   approach heading. At tick 1340 `planner.plan_base` again returned no command,
   and execution held at tick 1360. All three candidate routes began with turns
   at a signed ground clearance of −5.59 cm. This is a margin on the inflated
   grid, not a measured collision. The departure heuristic only tests backward
   motion when the goal projects behind the robot. That projection changed
   from −48.69 cm to +14.60 cm. Both initially overlapping grid cells were ahead,
   so the proposed forward departure failed the separation rule. The robot never
   tried a backward step. The next test should consider both directions based on
   local clearance and check the whole route before dispatch.

## Local evidence

Each run has a protocol, a decision log, a motion log, and SHA-256 hashes of its
source snapshot in the sibling `<run>-src` directory. Uncommitted Kinex and
Kinex-Sim changes were present. Two attempts per task on the same development
seed give paired diagnostics, not a general success rate.

| Task | Attempt | Third person for human review | Onboard observations | Evidence |
| --- | --- | --- | --- | --- |
| Moving target | 1 | [503 frames](../../../logs/device_regression/sam3-20261217-tOhUHY/moving/fresh_clean.mp4) | [HUD](../../../logs/device_regression/sam3-20261217-tOhUHY/moving/seed0_vlm_hud.mp4) | [Audit](../../../logs/device_regression/sam3-20261217-tOhUHY/moving/audit.json) |
| Moving target | 2 | [945 frames](../../../logs/device_regression/sam3-20261217-tOhUHY/moving2/fresh_clean.mp4) | [HUD](../../../logs/device_regression/sam3-20261217-tOhUHY/moving2/seed0_vlm_hud.mp4) | [Audit](../../../logs/device_regression/sam3-20261217-tOhUHY/moving2/recovered_audit.json) |
| Clutter | 1 | [296 frames](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter/fresh_clean.mp4) | [HUD](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter/seed0_vlm_hud.mp4) | [Audit](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter/audit.json) |
| Clutter | 2 | [228 frames](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter2/fresh_clean.mp4) | [HUD](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter2/seed0_vlm_hud.mp4) | [Audit](../../../logs/device_regression/sam3-20261217-tOhUHY/clutter2/audit.json) |

Third-person overview videos are 1280 × 720 at 25 fps with about 3× playback.
The HUD presents the actual sampled onboard views and their timestamps. Its
duration is independent of the overview. Only onboard views inform the controller.
The offline Newton evaluator and the spectator cameras are excluded from its
inputs. Neither hardware operation nor real-time performance was verified.
