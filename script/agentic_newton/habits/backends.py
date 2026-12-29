"""Backends the executive drives: the CPU synthetic world and live kinex-sim ROS 2 graphs.

Both expose one contract:

  clock                      SimClock (synthetic) or WallClock (ROS)
  await now()                robot time (simulator clock)
  await robot_state()        the robot_state reply, reduced to its onboard view
  read_state()               latest proprioception/tactile for the 50 Hz reflex (no I/O)
  await capture(camera)      the next RGB-D frame (RGBDFrame) with FK pose and tactile
  await execute(goal)        an ActionHandle; await handle.done -> result with end_s
  await stop()               /<robot>/stop
  squeeze()                  the hand's grip reflex (synthetic only; the kinex-sim
                             controllers run their own 50 Hz slip reflex)
  await judge()              SIMULATION-ONLY evaluator, for summaries only
  instruction                the task instruction text
"""
import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from camera_stream import SimClock, WallClock
from hardware import normal_tactile, onboard_observation
from robots import ROBOTS, robot_of_task
from sensors import RGBDFrame, pose_matrix, yaw_of


@dataclass
class ActionHandle:
    goal: dict
    start_s: float
    done: asyncio.Future = field(repr=False)


class KeyframeHook:
    """OVRTX RTPT keyframe requests. Each request names an event, the robot time, the camera, the RTPT
    accumulation steps (64-96, against 4 for the sensor stream) and the AgX display transform. The CPU
    backends write the request manifest (and the synthetic frame); the live phase renders the requests
    with the native renderer (render_native_keyframes)."""

    def __init__(self, folder, rtpt_steps=(64, 96), tone="agx", cameras=("camera_head",), limit=24):
        self.folder = Path(folder) if folder else None
        self.rtpt_steps, self.tone, self.cameras, self.limit = tuple(rtpt_steps), tone, cameras, limit
        self.requests = []

    def request(self, event, stamp_s, frame=None, **detail):
        if self.folder is None or len(self.requests) >= self.limit:
            return None
        k = len(self.requests)
        steps = int(self.rtpt_steps[min(k, 1)]) if event not in ("preempt", "episode_end") else int(self.rtpt_steps[1])
        row = {"index": k, "event": event, "stamp_s": float(stamp_s), "cameras": list(self.cameras),
               "rtpt_steps": steps, "tone": self.tone, **detail}
        if frame is not None:
            from grounding import encode_png
            self.folder.mkdir(parents=True, exist_ok=True)
            name = f"{k:03d}_{event}"
            np.savez_compressed(self.folder / f"{name}.npz", rgb=frame.rgb, depth=frame.depth)
            (self.folder / f"{name}.png").write_bytes(encode_png(frame.rgb))
            row.update(preview=f"{name}.npz", png=f"{name}.png", frame_stamp_s=float(frame.stamp_s),
                       camera=frame.camera, size=[int(frame.K.width), int(frame.K.height)])
        self.requests.append(row)
        return row

    def write(self):
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "keyframes.json").write_text(json.dumps(self.requests, indent=1))


def _read_onboard_state(robot, state):
    """Copy only FK poses and normal-contact measurements into the reflex snapshot."""
    def pose(value):
        if not value:
            return None
        return {k: list(value[k]) for k in ("position_m", "orientation_xyzw")}

    hands = {}
    for key, side in (("tactile", "right"), ("tactile_left", "left")):
        packet = state.get(key) or {}
        wrist = pose(packet.get("wrist_pose"))
        if wrist is None:
            continue
        closure = [np.clip(d["q_rad"] / 1.4, 0., 1.) for d in packet.get("digits", {}).values() if "q_rad" in d]
        hands[side] = dict(wrist, opposed_contact=bool(packet.get("opposed_contact")),
                           grip_normal_N=sum(float(z["normal_N"]) for z in packet.get("zones", {}).values()),
                           finger_closure=float(np.mean(closure)) if closure else 0.)
    tactile = normal_tactile(robot, state)
    holding = (bool((state.get("tactile") or {}).get("opposed_contact")) if robot == "g1"
               else bool(tactile.sum() > 1.))
    return {"time_s": float(state["time_s"]), "tactile_N": tactile, "holding": holding,
            "phase": state.get("phase"),
            "robot": {"base": pose(state.get("pelvis")) if robot == "g1" else None,
                      "camera_head": pose(state.get("cameras", {}).get("camera_head")), "hands": hands}}


class SyntheticBackend:
    """The synthetic world on a simulated 50 Hz clock (see synthetic.py)."""

    kind = "synthetic"

    def __init__(self, task_id, seed, camera_hz=5., camera_scale=.5, slip_after_pick_s=None, noise=True):
        from synthetic import SyntheticJudge, SyntheticRobot, make_world, PERIOD
        self.spec = robot_of_task(task_id)
        self.task_id, self.seed = task_id, seed
        self.world = make_world(task_id, seed)
        self.sim = SyntheticRobot(self.world, camera_scale, noise_seed=seed + 7 if noise else None)
        self._judge = SyntheticJudge(self.sim)
        self.clock, self.period = SimClock(), PERIOD
        self.camera_period = 1. / camera_hz
        self.instruction = self.world.instruction
        self._handle, self._task, self._seq = None, None, 0
        self.slip_after_pick_s = slip_after_pick_s
        self.stop_calls = 0

    async def start(self):
        self._task = asyncio.ensure_future(self._physics())

    async def close(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _physics(self):
        while True:
            held = self.sim.held
            self.sim.step()
            if self.slip_after_pick_s is not None and held is None and self.sim.held is not None:
                self.sim.inject_slip(self.slip_after_pick_s)
            self._resolve()
            await self.clock.advance(self.period)

    def _resolve(self):
        h = self._handle
        if h is not None and not h.done.done() and self.sim.result is not None:
            h.done.set_result({**self.sim.result, "end_s": self.sim.t, "goal": h.goal})
            self._handle = None

    async def now(self):
        return self.sim.t

    async def robot_state(self):
        return onboard_observation(self.spec.name, self.sim.robot_state())

    def read_state(self):
        state = self.sim.robot_state()
        state["time_s"] = self.sim.t
        return _read_onboard_state(self.spec.name, state)

    async def capture(self, camera="camera_head"):
        t = self.sim.t
        nxt = (np.floor(t / self.camera_period + 1e-9) + 1) * self.camera_period
        await self.clock.sleep(nxt - t)
        self._seq += 1
        return self.sim.frame(camera, self._seq)

    async def execute(self, goal):
        loop = asyncio.get_running_loop()
        if self._handle is not None and not self._handle.done.done():
            self._handle.done.set_result({"status": "aborted", "success": False, "message": "replaced",
                                          "end_s": self.sim.t, "goal": self._handle.goal})
        handle = ActionHandle(dict(goal), self.sim.t, loop.create_future())
        self._handle = handle
        self.sim.start(goal)
        self._resolve()
        return handle

    async def stop(self):
        self.stop_calls += 1
        ended = self.sim.end("stopped")
        self._resolve()
        return {"success": True, "message": "stopped" if ended else "idle", "generation": self.sim.generation}

    def squeeze(self):
        self.sim.squeeze()

    async def judge(self):
        """SIMULATION-ONLY."""
        return self._judge.measures()


class RosBackend:
    """A live kinex-sim graph (g1_newton or vega_wuji) through rclpy. Imports ROS lazily.

    Topics, services and actions are the device contracts (robots.py): <camera>/image (rgb8) and
    <camera>/depth (16UC1, mm) with equal stamps, <robot>/robot_state and world/judge
    (custom_interfaces/srv/Json), /<robot>/stop (std_srvs/Trigger), <robot>/execute_skill
    (custom_interfaces/action/Json). The camera pose comes from robot_state (FK), queried right after a
    frame arrives (the nearest 50 Hz robot_state sample to the exposure stamp, else a fresh query);
    pose_skew_s records the difference."""

    kind = "ros"

    def __init__(self, task_id, seed, instruction=None, cameras=("camera_head",), node_name="agentic_newton"):
        self.spec = robot_of_task(task_id)
        self.task_id, self.seed = task_id, seed
        self.clock = WallClock()
        self.instruction = instruction or ""
        self.cameras, self.node_name = cameras, node_name
        self._frames = {c: None for c in cameras}
        self._state, self._handle, self._seq = None, None, 0
        self._history = []
        self.first_frame_timeout_s = 180.

    async def start(self):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from custom_interfaces.action import Json
        from custom_interfaces.srv import Json as Query
        from sensor_msgs.msg import Image
        from std_srvs.srv import Trigger
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        if not rclpy.ok():
            rclpy.init()
        self._rclpy, self._Json, self._Query, self._Trigger = rclpy, Json, Query, Trigger
        node = self.node = rclpy.create_node(self.node_name)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(node)
        r = self.spec.name
        self.state_client = node.create_client(Query, f"{r}/robot_state")
        self.judge_client = node.create_client(Query, "world/judge")
        self.stop_client = node.create_client(Trigger, f"{r}/stop")
        self.action = ActionClient(node, Json, f"{r}/execute_skill")
        # the camera contract's frame QoS (kinex_sim_runtime FRAME_QOS): reliable, depth 1, volatile
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self._spin = asyncio.ensure_future(self._spinner())
        deadline = time.monotonic() + 120.
        while not (self.state_client.service_is_ready() and self.stop_client.service_is_ready()
                   and self.action.server_is_ready()):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{r} services are not ready")
            await asyncio.sleep(.1)
        # State first: a new camera subscriber makes the world render at once on its owner thread (the first
        # path-traced frame takes tens of seconds), which would hold the robot_state reply as well.
        self._state = await self._query(self.state_client, attempts=6, timeout_s=20.)
        self._pending = {c: {"image": {}, "depth": {}} for c in self.cameras}
        for camera in self.cameras:
            for kind in ("image", "depth"):
                node.create_subscription(Image, f"{camera}/{kind}",
                                         lambda m, c=camera, k=kind: self._on_image(c, k, m), qos)
        self._poller = asyncio.ensure_future(self._poll_state())
        # the first path-traced frame of each camera can take tens of seconds (renderer warm-up); the
        # episode starts only once every camera streams, so the fresh-frame timeout measures the stream.
        deadline = time.monotonic() + self.first_frame_timeout_s
        while any(self._frames[c] is None for c in self.cameras):
            if time.monotonic() > deadline:
                raise TimeoutError(f"no RGB-D frame from {[c for c in self.cameras if self._frames[c] is None]}")
            await asyncio.sleep(.05)

    async def _spinner(self):
        while True:
            self.executor.spin_once(timeout_sec=0.)
            await asyncio.sleep(.002)

    async def _poll_state(self, hz=50.):
        """robot_state at up to 50 Hz for the reflex fast path (the latest reply wins). A short history
        serves the camera pose nearest each frame's exposure stamp."""
        while True:
            try:
                self._state = await self._query(self.state_client)
                self._history = (self._history + [self._state])[-100:]
            except Exception:       # a transient service failure must not stop the poller
                pass
            await asyncio.sleep(1. / hz)

    def _state_at(self, stamp):
        rows = [s for s in self._history if s.get("cameras")]
        if not rows:
            return self._state
        return min(rows, key=lambda s: abs(float(s["time_s"]) - stamp))

    def _on_image(self, camera, kind, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        slot = self._pending[camera]
        slot[kind][stamp] = msg
        for k in ("image", "depth"):
            for old in [s for s in slot[k] if s < stamp - 1.]:
                del slot[k][old]
        both = sorted(set(slot["image"]) & set(slot["depth"]))
        if both:
            s = both[-1]
            self._frames[camera] = (s, slot["image"].pop(s), slot["depth"].pop(s))

    async def _await_future(self, future, timeout_s=30.):
        deadline = time.monotonic() + timeout_s
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError("ROS call timed out")
            await asyncio.sleep(.001)
        return future.result()

    async def _query(self, client, attempts=3, timeout_s=10.):
        for attempt in range(attempts):     # a request lost during discovery is sent again
            try:
                reply = await self._await_future(client.call_async(self._Query.Request()), timeout_s)
                break
            except TimeoutError:
                if attempt == attempts - 1:
                    raise
        if not reply.success:
            raise RuntimeError(reply.message)
        return json.loads(reply.response)

    async def now(self):
        return float(self._state["time_s"])

    async def robot_state(self):
        return onboard_observation(self.spec.name, self._state)

    def read_state(self):
        return _read_onboard_state(self.spec.name, self._state)

    def read_state_at(self, stamp_s):
        """Use the same nearest-FK history as the RGB-D camera transform."""
        return _read_onboard_state(self.spec.name, self._state_at(stamp_s))

    async def capture(self, camera="camera_head"):
        last = self._frames[camera][0] if self._frames[camera] else -1.
        while self._frames[camera] is None or self._frames[camera][0] <= last:
            await asyncio.sleep(.002)
        stamp, image, depth = self._frames[camera]
        rgb = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, 3)
        z = np.frombuffer(depth.data, np.uint16).reshape(depth.height, depth.width).astype(np.float32) * 1e-3
        state = self._state_at(stamp)
        if abs(float(state["time_s"]) - stamp) > .03:
            state = await self._query(self.state_client)
            self._state = state
        self.pose_skew_s = float(state["time_s"]) - stamp
        view = onboard_observation(self.spec.name, state)
        pose = view["cameras"][camera]
        T = pose_matrix(pose["position_m"], pose["orientation_xyzw"])
        if self.spec.name == "g1":
            p = view["pelvis"]
            base = np.array([p["position_m"][0], p["position_m"][1], yaw_of(p["orientation_xyzw"])])
        else:
            base = np.zeros(3)
        self._seq += 1
        return RGBDFrame(camera, stamp, rgb, z, self.spec.cameras[camera], T, normal_tactile(self.spec.name, state),
                         base, self._seq)

    async def execute(self, goal):
        loop = asyncio.get_running_loop()
        message = self._Json.Goal(request=json.dumps(goal))
        sent = await self._await_future(self.action.send_goal_async(message))
        start = await self.now()
        handle = ActionHandle(dict(goal), start, loop.create_future())
        if not sent.accepted:
            handle.done.set_result({"status": "rejected", "success": False, "end_s": start, "goal": goal})
            return handle

        async def finish():
            reply = await self._await_future(sent.get_result_async(), timeout_s=3600.)
            state = await self._query(self.state_client)
            self._state = state
            result = reply.result
            try:
                body = json.loads(result.response) if result.response else {}
            except (TypeError, ValueError):
                body = {}
            if not handle.done.done():
                handle.done.set_result({"status": "succeeded" if result.success else "aborted",
                                        "success": bool(result.success), "message": result.message,
                                        "end_s": float(state["time_s"]), "goal": goal, "result": body})
        self._handle = handle
        asyncio.ensure_future(finish())
        return handle

    async def stop(self):
        reply = await self._await_future(self.stop_client.call_async(self._Trigger.Request()), 5.)
        self._state = await self._query(self.state_client)
        return {"success": bool(reply.success), "message": reply.message,
                "generation": self._state.get("generation")}

    def squeeze(self):
        pass

    async def judge(self):
        """SIMULATION-ONLY."""
        return await self._query(self.judge_client)

    async def close(self):
        for task in (getattr(self, "_poller", None), getattr(self, "_spin", None)):
            if task:
                task.cancel()
        if getattr(self, "node", None):
            self.node.destroy_node()


def make_backend(kind, task_id, seed, **options):
    if kind == "synthetic":
        return SyntheticBackend(task_id, seed, **{k: v for k, v in options.items()
                                                  if k in ("camera_hz", "camera_scale", "slip_after_pick_s", "noise")})
    if kind == "ros":
        return RosBackend(task_id, seed, **{k: v for k, v in options.items() if k in ("instruction", "cameras")})
    raise ValueError(f"unknown backend {kind}")


__all__ = ["ActionHandle", "KeyframeHook", "SyntheticBackend", "RosBackend", "make_backend", "ROBOTS"]
