# Realtime HALO showcase

Run from the Kinex checkout with the workspace packages built, the sibling
`kinex-sim` HALO backend prepared and a ready Kinex ROS Jazzy Python project.
The compositor uses system Python with Pillow and NumPy, DejaVu fonts, FFmpeg
and FFprobe.

```bash
export PATH="$PATH:/home/fwu91/Documents/AgenticRobotics/kinex-sim/.venv/bin:$HOME/.pixi/bin"
npm run demo:halo
```

`KINEX_PYTHON_PROJECT` defaults to the sibling
`kinex-sim/.workspaces/halo-door/.kinex/python`. The showcase links that project
into one persistent workspace. Each invocation replaces its previous output in
`logs/halo_realtime_showcase`. Set `HALO_SHOWCASE_DIR` to a new directory to
keep separate runs. The harness only clears directories it marked as its own.

## Reading the results

The source trials save geometry from privileged world poses. A candidate
encodes that observation even if the source motion fails. The prior records
the strict source verdict. The guard uses chosen standard deviations of
3 cm for hinge position, 12 cm for opening, 4 cm for object height and 1 m
for approach distance. A geometry mismatch or out-of-range innovation
interrupts the habit before it issues a motion goal.

Only a strict held-out pass promotes a candidate. If the held-out sit fails,
seed 2 is retained as an extra diagnostic validation. Chains match only active
habits. Check each verdict in `summary.json` even when the command succeeds.
A successful command means the recordings and verification completed.
The simulator clock runs through planning and stage handoffs. Recorded
wall time estimates the interval from simulator time zero to the first
terminal telemetry sample, excluding setup before clock start and encoding.

Each episode directory holds raw video, a frame journal, paired ROS samples
and timestamped Kinex tool calls with store snapshots. The HUD uses the
nearest telemetry sample (including the first sample during initial discovery)
and events available at each frame. The map uses a minimum ring radius for
subpixel covariance. Live seat contact is an instantaneous diagnostic. The
strict sit verdict uses mean cushion-top hip support over the last 50 sit ticks.
The camera can be occluded by the interior partition on door approaches.

Re-render without launching a simulator using the original output location.

```bash
/usr/bin/python3 script/halo/render_hud_video.py logs/halo_realtime_showcase
```

The five HUDs and stitched reel retain 25 fps. The four separator cards
alternate 38 and 37 frames. `ffprobe.json` contains the decoded frame count,
format and duration checks for every generated MP4.

## Vision-driven box transfers

```bash
npm run verify:halo
npm run demo:locomanip
```

This requires the four-device HALO export and the HALO plugin's bounded
`turn_to` action. Kinex's Jazzy environment needs NumPy, OpenCV and SciPy.
The default output is `logs/halo_locomanip_showcase`. Use
`HALO_LOCOMANIP_DIR` to change it. A rerun replaces the previous marked
directory. All six realtime simulations share one workspace during a run.

The first two episodes teach and promote the doorway habit. The next two
teach and promote a box transfer on different local scenes. A walking carry
and a doorway carry then reuse the active transfer habit. Only a successful
held-out trial promotes a candidate. The chain uses scene geometry for the
doorway alone. A missing or clipped landmark triggers a bounded camera scan
toward the room interior. Missing detections never fall back to object poses.

Each transfer uses three paired acquisitions from the head and chest. The
estimator rejects incomplete silhouettes and requires at least 40 valid
pixels per accepted detection. It uses a horizontal front-face offset for
the known box dimensions, lateral silhouette edges for the axis-aligned
fixture, and an equal-area median for the horizontal pad. The visual
covariance uses the surface sample covariance divided by sample count plus
a 6 mm standard deviation floor per observation. The reported trace sums
both landmarks after the first and third acquisition. It measures model
uncertainty, which may omit calibration bias or correlations between views.

The transfer guard checks the original two heights and two planar distances
before each stage. Its prescribed standard deviations are 35 mm for each
height, 25 cm for the box range and 45 cm for the pad range. The pre-pick
estimates stay fixed through the carry. The simulator runs its frozen tracker
and reports contact and placement evidence. This tests visual goal selection
and physical execution in simulation. It does not test visual servoing
throughout the carry.

After each simulation stops, the scorer compares the persisted observations
to the nearest recorded scene sample at acquisition. In `summary.json`,
`perceived_box_xyz` is the visual estimate, `box_xyz` is the judge's final box
position and `target_error_m` is the physical XY placement error. The HUD
shows those initial visual landmarks with magnified uncertainty rings and
live G1 orientation. Box height and target error are replay diagnostics.
The inset uses the nearest annotated RGB frame from the head RGB-D stream.
A short final frame hold makes the verdict visible after the clock stops.

```bash
/usr/bin/python3 script/halo/render_locomanip_hud.py logs/halo_locomanip_showcase
```

This rebuilds the three 1600×720 HUDs and the combined reel from the six
960×540 recordings. See `ffprobe.json` for the verified video properties.

## Five-finger transfers

```bash
npm run demo:dex
```

This requires the HALO dexterous tasks in the sibling `kinex-sim`
(`halo/dex-pick-place`, `halo/dex-locomanip`, `halo/door-dex-pick-place`).
There the G1 carries two Inspire RH56 hands. The default output is
`logs/halo_dex_showcase`. Use `HALO_DEX_DIR` to change it. Every episode runs
in 50 Hz realtime mode without pauses. All seven episodes share one workspace,
so the priors, habit registry and outcomes accumulate across them.

The door is taught and promoted first. The source episode then grasps an
upright can with RGB-D estimates and saves the `dex-grasp` prior and a
candidate `halo-dex-pick-place` habit. A held-out block with another height
and mass promotes the candidate. Before that block is grasped, a probe 30 cm
above the perceived object must stop the habit as `outside_tube`, before any
motion goal. A walking carry and a doorway chain then reuse the active habit.
`transfer.mjs` holds the mission for both transfer showcases.

`observe_dex_rgbd.py` reuses the box observer's three head and chest
acquisitions with the `dex` colour mode. The coral object uses two red hue
bands (H at most 6 or at least 166, S at least 160). A wider band matches the
bedroom rug and curtains. The object height is the median top-face height
minus 60 mm. Its centre is the median of the visible side, moved 30 mm along
the horizontal viewing ray. The pad estimator is unchanged. The habit guards
the two heights and the two initial ranges with the box transfer's
tolerances. Telemetry polls `g1/scene_state` only to score the estimates
and to draw replay bars after the simulator stops.

### Tactile closure

The hand reports `g1/robot_state.tactile`: the right wrist pose from forward
kinematics, normal force and wrist-frame centre of pressure for the thumb,
four fingers and palm, and each digit's angle, target and stall state. The
Inspire RH56DFTP measures these. Shear forces, friction ratios and simulator
object poses never enter the perception, belief, control or habit loops;
`sim_eval` and the scene stream serve only scoring and replay.

`dex_pick` ends with `GRASP_CONFIRMED` or `GRASP_INSUFFICIENT_CONTACTS`.
`tactile.py` turns the snapshot into a contact innovation
`[1 - opposed, 1 - any closing digit stalled]`, checked by an
`InnovationMonitor` (σ 0.2, τ 1). On a miss the habit logs that surprise,
lists the digits that closed empty or stalled, re-observes the object from
both cameras (the pad has not moved and stays out of view beside the stand),
checks the refreshed height against the prior and the shift against the
previous belief, and retries. After two retries, or on a guard surprise, it
aborts. The mission persists the refreshed belief.

On `GRASP_CONFIRMED`, `observe_contact.py` estimates the object centre from
the wrist pose: across the aperture and along the palm from the midpoint of
the thumb and finger pressure centres, along the fingers from the nominal
grasp offset (0.21, 0.062, 0) m. Its covariance is σ (1.2, 0.8, 1.5) cm on the
wrist axes, rotated to the world. `BeliefGraph.observe_contact` fuses it with
the visual belief, sets `contact_confirmed` and the harness persists the
result. `summary.json` records `cov_trace_after_vision`,
`cov_trace_after_tactile`, `tactile_reaim_attempts`, `slip_arrests`,
`grasp_attempts`, and, for evaluation only, `tactile_est_err_cm` and
`fused_est_err_cm` against the object at the snapshot time.

`05_dex_tactile_reaim` runs the promoted habit on the held-out block with the
first aim moved 5.5 cm to the robot's right. The first grasp closes on air,
the second is confirmed and fused, and the block is placed. Vision is far
tighter than the contact estimate, so the fused trace drops only slightly.

During every carry a 50 Hz reflex in the simulator's controller watches grip
force, finger angles and pressure centres and squeezes on a slip
(`SLIP_ARRESTED`). The HUD shows the six zone forces from the tactile stream
and the `GRASP_CONFIRMED`, `TACTILE_REAIM` and `SLIP_ARRESTED` badges.

Contact forces in the tactile bars and `max_*_N` sum all mesh contact points
on the object. They overstate the true force: each finger servo is limited
to 1 N·m.

```bash
/usr/bin/python3 script/halo/render_dex_hud.py logs/halo_dex_showcase
```

This rebuilds the four HUDs and `00_hsah_dex_realtime_showcase.mp4`.
