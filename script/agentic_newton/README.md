# agentic_newton

An asynchronous visual-tactile executive (Kinex Async), an
onboard RGB-D `visnav` mapper and a dual-robot evaluation harness for the
kinex-sim `g1_newton` (14 tasks) and `vega_wuji` (7 desk tasks) simulators.
Every perception, belief, map and habit input is onboard: RGB-D, intrinsics,
camera poses from forward kinematics, odometry, joint proprioception and
normal-force tactile. The simulators' judges are read only after an episode,
for summaries, and are marked `sim_only`.

| File | Role |
| --- | --- |
| `sensors.py` | `Intrinsics`, `RGBDFrame`, pose helpers, pixel convention |
| `hardware.py` | onboard whitelist of `robot_state`; rejects shear and privileged keys |
| `robots.py` | ROS/native contracts and task catalogs of both robots |
| `camera_stream.py` | `ChangeGate`, `AsyncVisualTactileWatcher`, `GenerationFence`, `preempt`, `ReflexLoop` |
| `grounding.py` | normalised `[0..1000]` boxes/points to 3D with covariance; offline and VLM grounders |
| `visnav.py` | log-odds occupancy, frontiers, clearance-aware A*, doorway mode, FOV search, corridor yield |
| `synthetic.py` | deterministic CPU stand-in (ray-cast RGB-D, kinematic skills, scripted disturbances) |
| `habits/executive.py` | the shared executive, `sync` and `kinex-async` modes |
| `habits/backends.py` | synthetic and live ROS backends, keyframe requests |
| `habits/workspace.py` | Calls the belief, habit and task_graph device implementations in process for standalone evaluation |
| `habits/live.py` | live orchestration on the GPU (VRAM check, concurrency cap, launch/stop) |
| `run_eval.py` | episodes, A/B runs and summaries |

## Modes

`sync` grounds a fresh frame, acts, and waits for the action to end. Corridor
and slip checks run only between actions. `kinex-async` runs the watcher,
the change-gated grounding worker and the 50 Hz reflex beside execution. A
hazard (an unmapped blocker in the corridor, a tracked target that moved more
than 15 cm, a slip, a contact) increments the generation, calls
`/<robot>/stop` and records `interrupt_latency_ms` (robot clock, from the
frame that showed the hazard to the stop reply) and `stop_wall_ms`. Results
of an older generation are fenced. Both modes wait for a frame with
`stamp > action_end` before the next decision.

The reflex reads proprioception and tactile only and never awaits the
planner. On the kinex-sim robots the controller's own 50 Hz slip reflex runs
in the simulator; the executive's reflex polls `robot_state` and can stop.

## Grounding

A box `[ymin, xmin, ymax, xmax]` or point `[y, x]` in `[0, 1000]` maps to
the continuous image coordinate `n / 1000 * size`; the pixel index is that
minus 0.5. A pixel back-projects through the registered depth `Z` as
`((u + o - cx) Z / fx, (v + o - cy) Z / fy, Z)` and then through the FK
camera pose. The offset `o` is 0.5 for g1_newton (its perception) and 0 for
vega_wuji (its back-projection). The two conventions differ by half a pixel.
Check them against live frames before relying on sub-pixel accuracy. Point
depth is interpolated in `1 / Z`, which is exact on planes. The covariance is
the first-order propagation of pixel, depth (`a + b Z^2`) and extrinsic
errors. It omits correlated calibration bias.

The offline grounder segments palette hues after the kinex-sim AgX display
transform. `AGENTIC_VLM_PROVIDER=gemini|openai|ollama` with
`AGENTIC_VLM_MODEL`, `AGENTIC_VLM_BASE_URL` and the provider key selects the
HTTP adapter (Gemini `generateContent`, not the Live websocket API).

## Workspaces

`--clean` gives each episode a fresh Kinex workspace. `--persist-workspace D`
keeps priors, the habit registry, outcomes and task graphs across episodes and
resets episode beliefs. The first successful episode registers a candidate
habit and its prior. A successful episode on another seed promotes it. The
prior seeds the next search heading. Outcomes use the executive's onboard
verdict, never the judge.

## Running

```bash
export PATH="$PATH:/home/fwu91/Documents/AgenticRobotics/kinex-sim/.venv/bin:$HOME/.pixi/bin"
PY=/home/fwu91/Documents/AgenticRobotics/kinex-sim/.venv/bin/python
$PY -m pytest -q script/agentic_newton/tests
npm run test:devices  # Set KINEX_PYTHON_PROJECT to a prepared Jazzy project for the service test
$PY script/agentic_newton/run_eval.py --backend synthetic --tasks async --mode ab --seeds 0-2
$PY script/agentic_newton/habits/live.py --tasks async --mode ab --seeds 1000-1002 \
    --out logs/agentic_newton_eval/live-ab --keyframes
```

The synthetic backend is a kinematic stand-in for tests and dry runs. Its
numbers show that the mechanisms work, not how the robots perform.

## Live integration notes (g1_newton)

These come from live runs on the GPU and are encoded in the code and tests.

- The first path-traced frame of a camera takes tens of seconds. A new
  camera subscriber makes the world render on its owner thread, which also
  answers `robot_state`. `RosBackend.start` therefore queries the state first,
  then subscribes with the contract's frame QoS (reliable, depth 1), and
  starts the episode only when every camera streams.
- The world runs well below real time while it renders (about 0.25x on the
  shared RTX A4500). The episode budget is robot time. When it runs out, the
  executive stops the robot.
- The native `pick` takes the object's axis at mid-height and the supporting
  surface. `grounding.upright_geometry` measures both from one RGB-D frame:
  the 97th height percentile of the object's points, and the densest 1 cm
  height bin of an annulus around it. A `face` along the nearest table-edge
  axis comes from `table_yaw_at`. The visible-surface centroid sat 2-6 cm
  high and knocked the cylinder over.
- An object rising with the hand during its own `pick` is not a moved
  target. Once tactile contact is felt, the shift no longer preempts.
  `ContactArrest` ignores `pick` and `place`, because their contact is the
  purpose.
- While the robot holds an object, the head camera sees the hand and the
  object 0.4-0.6 m ahead. No hand pose is published to mask them, so the
  corridor check starts at 0.75 m during a carry.
- The executive never guesses the target: an instruction without a colour
  fails the episode.

Keyframes: the executive requests keyframes at the pick, the place, each
preemption and the episode end, with 64-96 RTPT steps and AgX. Over ROS it can
save only the published camera frames (the stream's RTPT step count). Rendering
the requested step count needs a native hook in kinex-sim, which this
directory does not change.
