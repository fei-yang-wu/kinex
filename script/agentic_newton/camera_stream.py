"""Asynchronous visual-tactile watcher, generation fencing and the 50 Hz reflex fast path.

The pattern follows Kinex Async continuous visual-tactile executive design: perception runs as a
continuous stream next to execution instead of between actions.

  ChangeGate                  decides whether a frame differs enough from the
                              last grounded one to justify a VLM/grounder call
                              (ego-motion compensated depth residual, RGB delta
                              for a still camera, tactile delta, keepalive).
  AsyncVisualTactileWatcher   captures RGB-D + tactile continuously, runs cheap
                              local hazard detectors on every frame, queues
                              gated change events and serves the post-action
                              fresh-frame barrier (frame_ts > action_end_ts).
  GenerationFence, preempt    in-flight barge-in: generation++, then the
                              robot's /<robot>/stop, with interrupt_latency_ms
                              (robot clock, hazard frame to stop reply) and
                              stop_wall_ms (wall time of the stop call). Work
                              tagged with an older generation is discarded.
  ReflexLoop                  50 Hz servo and tactile slip/contact arrest on
                              proprioception only; never awaits the planner.

Times: stamp_s and clock.now() are robot time (the simulator clock in
simulation). Wall times are measured with time.perf_counter.
"""
import asyncio
import heapq
import itertools
import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- clocks
class WallClock:
    def now(self):
        return time.monotonic()

    async def sleep(self, dt):
        await asyncio.sleep(max(0., dt))


class SimClock:
    """A clock advanced by a simulator loop. sleep() resolves when the simulator reaches the deadline, so a
    run is deterministic and as fast as the CPU allows."""

    def __init__(self, t0=0.):
        self.t = float(t0)
        self._sleepers, self._seq = [], itertools.count()

    def now(self):
        return self.t

    async def sleep(self, dt):
        if dt <= 0:
            await asyncio.sleep(0)
            return
        future = asyncio.get_running_loop().create_future()
        heapq.heappush(self._sleepers, (self.t + dt - 1e-9, next(self._seq), future))
        await future

    async def advance(self, dt, settle=6):
        self.t += dt
        while self._sleepers and self._sleepers[0][0] <= self.t:
            _, _, future = heapq.heappop(self._sleepers)
            if not future.done():
                future.set_result(None)
        for _ in range(settle):
            await asyncio.sleep(0)


async def wait_first(clock, awaitable, timeout_s):
    """Await with a timeout on the given clock; returns (done, result)."""
    task = asyncio.ensure_future(awaitable)
    timer = asyncio.ensure_future(clock.sleep(timeout_s))
    done, _ = await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
    if task in done:
        timer.cancel()
        return True, task.result()
    task.cancel()
    return False, None


# ---------------------------------------------------------------- change gate
@dataclass
class GateConfig:
    stride: int = 2                 # pixel subsampling for the comparisons
    rgb_tol: int = 40               # a pixel changed: max channel |difference| above this (8-bit) ...
    rgb_fraction: float = .002      # ... in at least this fraction of the (subsampled) image, still camera
    depth_tol_m: float = .06        # depth residual counted as a change ...
    depth_rel: float = .03          # ... or this fraction of the depth, whichever is larger
    depth_fraction: float = .03     # fraction of comparable pixels that must change
    min_changed_px: int = 12        # and at least this many (subsampled) pixels
    tactile_delta_N: float = 1.0    # any channel
    contact_N: float = .5           # summed normal force that counts as contact
    keepalive_s: float = 3.0        # ground at least this often
    still_m: float = .01
    still_rad: float = .01


@dataclass
class GateDecision:
    fire: bool
    reasons: list
    scores: dict


class ChangeGate:
    """Compare a frame with the last grounded reference. accept() moves the reference.

    The RGB test needs a still camera. After ego-motion (a turn, a step) the RGB reference re-bases on the
    first frame of the new viewpoint, so a scene change after the camera stops is still seen at once; the
    depth test, which compensates ego-motion, covers the moving frames themselves."""

    def __init__(self, config=None):
        self.config = config or GateConfig()
        self.reference = None
        self.rgb_reference = None

    def accept(self, frame):
        self.reference = self.rgb_reference = frame

    def check(self, frame):
        c, ref = self.config, self.reference
        if ref is None:
            return GateDecision(True, ["first"], {})
        reasons, scores = [], {}
        changed, comparable = depth_residual(ref, frame, c)
        scores.update(depth_changed_px=int(changed), depth_comparable_px=int(comparable),
                      depth_fraction=float(changed / max(comparable, 1)))
        if changed >= c.min_changed_px and changed > c.depth_fraction * comparable:
            reasons.append("depth")
        rgb_ref = self.rgb_reference if self.rgb_reference is not None else ref
        if not _still(rgb_ref.T_world_cam, frame.T_world_cam, c):
            self.rgb_reference = rgb_ref = frame        # new viewpoint: re-base the RGB comparison
            scores["rgb_rebased"] = True
        else:
            sub = lambda f: f.rgb[::c.stride, ::c.stride].astype(np.int16)   # noqa: E731
            moved = np.abs(sub(frame) - sub(rgb_ref)).max(-1) > c.rgb_tol
            scores["rgb_changed_px"] = int(moved.sum())
            scores["rgb_fraction"] = float(moved.mean())
            if moved.sum() >= c.min_changed_px and moved.mean() > c.rgb_fraction:
                reasons.append("rgb")
        a, b = np.asarray(ref.tactile_N, float), np.asarray(frame.tactile_N, float)
        if a.shape == b.shape and a.size:
            scores["tactile_delta_N"] = float(np.abs(b - a).max())
            if scores["tactile_delta_N"] > c.tactile_delta_N or (a.sum() > c.contact_N) != (b.sum() > c.contact_N):
                reasons.append("tactile")
        if frame.stamp_s - ref.stamp_s >= c.keepalive_s:
            reasons.append("keepalive")
        return GateDecision(bool(reasons), reasons, scores)


def _still(Ta, Tb, c):
    dR = Ta[:3, :3].T @ Tb[:3, :3]
    angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
    return np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) < c.still_m and angle < c.still_rad


def depth_residual(ref, cur, c):
    """Changed and comparable pixel counts: the reference's world points, moved into the current camera
    (forward kinematics gives both poses), against the depth measured there. A static scene predicts its
    own depth; a moving target, obstacle or person does not."""
    pts = ref.points(c.stride).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    T = np.linalg.inv(cur.T_world_cam)
    cam = pts @ T[:3, :3].T + T[:3, 3]
    cam = cam[cam[:, 2] > .05]
    u, v, z = cur.K.project(cam)
    ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
    inside = (ui >= 0) & (vi >= 0) & (ui < cur.K.width) & (vi < cur.K.height)
    ui, vi, z = ui[inside], vi[inside], z[inside]
    measured = cur.depth[vi, ui]
    ok = np.isfinite(measured) & (measured > .05)
    tol = np.maximum(c.depth_tol_m, c.depth_rel * z[ok])
    changed = np.abs(measured[ok] - z[ok]) > tol
    return int(changed.sum()), int(ok.sum())


# ---------------------------------------------------------------- watcher
@dataclass
class Hazard:
    kind: str                 # obstacle | target_shift | slip | contact | ...
    stamp_s: float            # robot time of the frame or tactile sample that showed it
    detail: dict = field(default_factory=dict)


@dataclass
class ChangeEvent:
    frame: object
    decision: GateDecision


class AsyncVisualTactileWatcher:
    """Continuous capture. ``capture`` is an async callable returning the next RGBDFrame (it paces itself
    by the camera). ``detectors`` are cheap per-frame callables frame -> Hazard | None; ``on_hazard`` is
    awaited at once for each hazard (the barge-in path). Gated change events are coalesced: a slow
    consumer receives the newest frame, never a backlog."""

    def __init__(self, capture, clock, gate=None, detectors=(), on_hazard=None, on_frame=None, history=4):
        self.capture, self.clock, self.gate = capture, clock, gate or ChangeGate()
        self.detectors, self.on_hazard, self.on_frame = list(detectors), on_hazard, on_frame
        self.latest, self.history = None, []
        self._history_len = history
        self._new = asyncio.Event()
        self._event = None
        self._event_ready = asyncio.Event()
        self.frames = self.gated_out = self.fired = 0
        self.hazards = []
        self._task = None
        self.paused_detectors = False

    def start(self):
        self._task = asyncio.ensure_future(self.run())
        return self._task

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def run(self):
        while True:
            frame = await self.capture()
            await self.push(frame)

    async def push(self, frame):
        self.latest = frame
        self.history = (self.history + [frame])[-self._history_len:]
        self.frames += 1
        if self.on_frame is not None:
            self.on_frame(frame)
        self._new.set()
        self._new = asyncio.Event()
        if not self.paused_detectors:
            for detect in self.detectors:
                hazard = detect(frame)
                if hazard is not None:
                    self.hazards.append(hazard)
                    if self.on_hazard is not None:
                        await self.on_hazard(hazard, frame)
        decision = self.gate.check(frame)
        if decision.fire:
            self.fired += 1
            self._event = ChangeEvent(frame, decision)
            self._event_ready.set()
        else:
            self.gated_out += 1

    async def next_event(self):
        """The newest gated change; the consumer calls gate.accept(frame) once it grounds the frame."""
        await self._event_ready.wait()
        self._event_ready.clear()
        event, self._event = self._event, None
        return event

    def pending_event(self):
        if not self._event_ready.is_set():
            return None
        self._event_ready.clear()
        event, self._event = self._event, None
        return event

    async def fresh_frame(self, after_s, timeout_s=5.):
        """Post-action invariant: a frame exposed strictly after ``after_s`` (robot time)."""
        start = self.clock.now()
        while self.latest is None or self.latest.stamp_s <= after_s:
            remaining = timeout_s - (self.clock.now() - start)
            if remaining <= 0:
                raise TimeoutError(f"no frame newer than {after_s:.3f} s within {timeout_s} s")
            await wait_first(self.clock, self._new.wait(), remaining)
        return self.latest

    def stats(self):
        return {"frames": self.frames, "gate_fired": self.fired, "gate_skipped": self.gated_out,
                "hazards": len(self.hazards)}


# ---------------------------------------------------------------- generation fence and preemption
class StaleGeneration(RuntimeError):
    pass


class GenerationFence:
    """Monotonic command generation. Every dispatch, setpoint and grounding result carries the generation
    it was issued under; anything older than the current one is fenced off."""

    def __init__(self):
        self.generation = 0
        self.log = []

    def bump(self, reason, stamp_s=None):
        self.generation += 1
        self.log.append({"generation": self.generation, "reason": reason, "stamp_s": stamp_s})
        return self.generation

    def current(self, generation):
        return generation == self.generation

    def check(self, generation, what="result"):
        if generation != self.generation:
            raise StaleGeneration(f"{what} of generation {generation} fenced (current {self.generation})")


@dataclass
class Interrupt:
    generation: int
    reason: str
    hazard_stamp_s: float
    stop_sent_s: float
    stop_ack_s: float
    interrupt_latency_ms: float
    stop_wall_ms: float
    backend_reply: dict


async def preempt(fence, backend, reason, hazard_stamp_s):
    """Barge in: bump the generation first (so in-flight work is already stale), then stop the robot."""
    generation = fence.bump(reason, hazard_stamp_s)
    sent = await backend.now()
    wall = time.perf_counter()
    reply = await backend.stop()
    stop_wall_ms = (time.perf_counter() - wall) * 1e3
    ack = await backend.now()
    return Interrupt(generation, reason, float(hazard_stamp_s), float(sent), float(ack),
                     float((ack - hazard_stamp_s) * 1e3), float(stop_wall_ms), dict(reply or {}))


# ---------------------------------------------------------------- reflex fast path
class SlipArrest:
    """Tactile slip: while holding, the summed normal grip force falls by ``drop`` of its recent peak within
    ``window_s``. Normal force only (no shear exists on the hardware)."""

    def __init__(self, drop=.3, window_s=.12, min_grip_N=1.0):
        self.drop, self.window_s, self.min_grip_N = drop, window_s, min_grip_N
        self.samples = []

    def __call__(self, state):
        if not state.get("holding"):
            self.samples = []
            return None
        t, grip = state["time_s"], float(np.sum(state["tactile_N"]))
        self.samples = [(ts, g) for ts, g in self.samples if t - ts <= self.window_s] + [(t, grip)]
        peak = max(g for _, g in self.samples)
        if peak >= self.min_grip_N and grip < (1 - self.drop) * peak:
            self.samples = [(t, grip)]
            return Hazard("slip", t, {"grip_N": grip, "peak_N": peak})
        return None


class ContactArrest:
    """Unexpected contact while reaching: any normal channel above ``max_N``."""

    def __init__(self, max_N=25.):
        self.max_N = max_N

    def __call__(self, state):
        if state.get("holding"):
            return None
        peak = float(np.max(state["tactile_N"])) if len(state["tactile_N"]) else 0.
        return Hazard("contact", state["time_s"], {"peak_N": peak}) if peak > self.max_N else None


class ReflexLoop:
    """A fixed-rate loop on proprioception and tactile alone. ``read_state`` is synchronous and cheap
    (latest robot_state / joint stream, no rendering, no network round trip to a planner). ``servo`` is
    called with the setpoint of the current generation only; ``guards`` return Hazards handled by
    ``on_hazard`` synchronously inside the tick (squeeze, halt) and queued for the planner."""

    def __init__(self, read_state, clock, fence, rate_hz=50., servo=None, guards=(), on_hazard=None):
        self.read_state, self.clock, self.fence = read_state, clock, fence
        self.period = 1. / rate_hz
        self.servo, self.guards, self.on_hazard = servo, list(guards), on_hazard
        self._setpoint = None
        self.ticks, self.tick_times, self.hazards, self.rejected = 0, [], [], 0
        self.queue = asyncio.Queue()
        self._task = None

    def set_setpoint(self, generation, value):
        if not self.fence.current(generation):
            self.rejected += 1
            return False
        self._setpoint = (generation, value)
        return True

    def clear_setpoint(self):
        self._setpoint = None

    def start(self):
        self._task = asyncio.ensure_future(self.run())
        return self._task

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def tick(self):
        state = self.read_state()
        self.ticks += 1
        self.tick_times.append(self.clock.now())
        for guard in self.guards:
            hazard = guard(state)
            if hazard is not None:
                self.hazards.append(hazard)
                if self.on_hazard is not None:
                    self.on_hazard(hazard, state)
                self.queue.put_nowait(hazard)
        if self.servo is not None and self._setpoint is not None:
            generation, value = self._setpoint
            if self.fence.current(generation):
                self.servo(state, value)
            else:
                self._setpoint = None
                self.rejected += 1

    async def run(self):
        next_t = self.clock.now()
        while True:
            self.tick()
            next_t += self.period
            await self.clock.sleep(next_t - self.clock.now())

    def stats(self):
        gaps = np.diff(self.tick_times) if len(self.tick_times) > 1 else np.zeros(1)
        return {"ticks": self.ticks, "rate_hz": 1. / self.period, "max_gap_ms": float(gaps.max() * 1e3),
                "mean_gap_ms": float(gaps.mean() * 1e3), "hazards": len(self.hazards),
                "stale_setpoints_rejected": self.rejected}
