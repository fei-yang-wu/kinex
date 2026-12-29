"""Deterministic synthetic frames and a mock robot backend for the CPU tests (no GPU, no ROS)."""
import asyncio

import numpy as np

from camera_stream import SimClock
from sensors import Intrinsics, RGBDFrame, look_optical
from synthetic import Box, Cylinder, render

K = Intrinsics.from_fov(160, 100, 68., pixel_offset=.5)


def frame(prims, eye=(0., 0., 1.2), target=(3., 0., .6), stamp=0., tactile=(), base=(0., 0., 0.), K_=K, seq=0):
    T = look_optical(np.asarray(eye, float), np.asarray(target, float))
    rgb, depth = render(prims, K_, T)
    return RGBDFrame("camera_head", stamp, rgb, depth, K_, T, np.asarray(tactile, float), np.asarray(base, float), seq)


def scene(obj_xy=(2.5, 0.), person=None):
    prims = [Box("table", [2.5, 0., .375], [.4, .3, .375], (.55, .45, .35), "table"),
             Box("obj", [obj_xy[0], obj_xy[1], .81], [.03, .03, .06], (.86, .22, .16), "object"),
             Box("wall", [5., 0., 1.2], [.05, 3., 1.2], (.72, .72, .70), "wall")]
    if person is not None:
        prims.append(Cylinder("person", person, 0., 1.7, .22, (.62, .55, .50), "person"))
    return prims


class MockBackend:
    """A robot that executes timed goals on a SimClock and counts /stop calls (ROS stub)."""

    def __init__(self, frames=None, camera_period=.1, stop_delay_s=0.):
        self.clock = SimClock()
        self.frames = frames or (lambda t, seq: frame(scene(), stamp=t, seq=seq))
        self.camera_period, self.stop_delay_s = camera_period, stop_delay_s
        self.stops, self.goals, self.seq = 0, [], 0
        self.handle = None
        self.state = {"time_s": 0., "tactile_N": np.zeros(6), "holding": False}
        self.squeezed = 0
        self._task = None

    async def start(self):
        self._task = asyncio.ensure_future(self._run())

    async def _run(self):
        while True:
            await self.clock.advance(.02)
            self.state["time_s"] = self.clock.now()
            h = self.handle
            if h is not None and not h["future"].done() and self.clock.now() >= h["end"]:
                h["future"].set_result({"status": "succeeded", "success": True, "end_s": self.clock.now()})

    async def close(self):
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    async def now(self):
        return self.clock.now()

    def read_state(self):
        return dict(self.state)

    async def capture(self, camera="camera_head"):
        t = self.clock.now()
        nxt = (np.floor(t / self.camera_period + 1e-9) + 1) * self.camera_period
        await self.clock.sleep(nxt - t)
        self.seq += 1
        return self.frames(self.clock.now(), self.seq)

    async def execute(self, goal, duration=1.):
        from habits.backends import ActionHandle
        future = asyncio.get_running_loop().create_future()
        self.handle = {"future": future, "end": self.clock.now() + goal.get("seconds", duration)}
        self.goals.append(goal)
        return ActionHandle(goal, self.clock.now(), future)

    async def stop(self):
        self.stops += 1
        if self.stop_delay_s:
            await self.clock.sleep(self.stop_delay_s)
        h = self.handle
        if h is not None and not h["future"].done():
            h["future"].set_result({"status": "aborted", "success": False, "message": "stopped",
                                    "end_s": self.clock.now()})
        return {"success": True, "message": "stopped", "generation": self.stops}

    def squeeze(self):
        self.squeezed += 1


def run(coro):
    return asyncio.run(coro)
