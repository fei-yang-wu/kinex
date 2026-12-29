"""Change gating, the post-action fresh-frame invariant, generation fencing, preemption bookkeeping and the
50 Hz reflex fast path."""
import asyncio

import numpy as np
import pytest

from camera_stream import (AsyncVisualTactileWatcher, ChangeGate, GateConfig, GenerationFence, Hazard, ReflexLoop,
                           SimClock, SlipArrest, ContactArrest, StaleGeneration, preempt, wait_first)
from helpers import MockBackend, frame, run, scene
from synthetic import Box


def test_gate_skips_an_idle_scene_and_fires_on_a_moved_target():
    gate = ChangeGate()
    first = frame(scene(), stamp=0.)
    assert gate.check(first).reasons == ["first"]
    gate.accept(first)
    idle = gate.check(frame(scene(), stamp=.1))
    assert not idle.fire and idle.scores["depth_changed_px"] == 0
    # A 30 cm teal pad slides 25 cm on the table: 1 cm thick, so depth barely changes; colour does.
    pad = lambda y: scene() + [Box("pad", [2.4, y, .755], [.15, .15, .005], (.04, .55, .62), "mat")]   # noqa: E731
    near = dict(eye=(1.7, 0., 1.25), target=(2.4, 0., .75))      # the robot at its place stance
    gate.accept(frame(pad(-.1), stamp=.2, **near))
    assert not gate.check(frame(pad(-.1), stamp=.25, **near)).fire
    moved = gate.check(frame(pad(.15), stamp=.3, **near))
    assert moved.fire and "rgb" in moved.reasons and "depth" not in moved.reasons


def test_gate_fires_on_an_obstacle_entering_and_on_keepalive():
    gate = ChangeGate(GateConfig(keepalive_s=2.))
    gate.accept(frame(scene(), stamp=0.))
    person = gate.check(frame(scene(person=(1.5, 0.)), stamp=.1))
    assert person.fire and {"depth", "rgb"} <= set(person.reasons)
    stale = gate.check(frame(scene(), stamp=2.5))
    assert stale.reasons == ["keepalive"]


def test_gate_compensates_ego_motion_of_a_static_scene():
    """A camera that moved 5 cm and turned 1 degree sees a static scene: the FK-compensated depth residual
    stays below the gate; the RGB delta is not used for a moving camera."""
    gate = ChangeGate()
    gate.accept(frame(scene(), eye=(0., 0., 1.2), target=(3., 0., .6), stamp=0.))
    moved = gate.check(frame(scene(), eye=(.05, .01, 1.2), target=(3., .06, .6), stamp=.1))
    assert not moved.fire, moved
    assert "rgb_delta" not in moved.scores and moved.scores["depth_fraction"] < .03


def test_gate_fires_on_tactile_change():
    gate = ChangeGate()
    gate.accept(frame(scene(), tactile=[0, 0, 0, 0, 0, 0]))
    assert "tactile" in gate.check(frame(scene(), stamp=.1, tactile=[3, 2, 2, 0, 0, 1])).reasons
    gate.accept(frame(scene(), stamp=.1, tactile=[3, 2, 2, 0, 0, 1]))
    assert not gate.check(frame(scene(), stamp=.2, tactile=[3.2, 2, 2, 0, 0, 1])).fire


def test_watcher_coalesces_events_and_counts_skipped_frames():
    async def main():
        b = MockBackend()
        await b.start()
        w = AsyncVisualTactileWatcher(b.capture, b.clock)
        w.start()
        await b.clock.sleep(1.)
        event = w.pending_event()
        assert event is not None and event.decision.reasons == ["first"]
        w.gate.accept(event.frame)
        before = w.stats()
        await b.clock.sleep(1.)
        after = w.stats()
        stats = {k: after[k] - before[k] for k in after}
        await w.stop()
        await b.close()
        return stats
    stats = run(main())
    assert stats["frames"] >= 9 and stats["gate_fired"] == 0 and stats["gate_skipped"] == stats["frames"]


def test_post_action_fresh_frame_invariant():
    """After an action ends at t_end the next decision gets a frame with stamp > t_end, never the cached one."""
    async def main():
        b = MockBackend(camera_period=.1)
        await b.start()
        w = AsyncVisualTactileWatcher(b.capture, b.clock)
        w.start()
        await b.clock.sleep(.35)
        handle = await b.execute({"skill": "stand", "seconds": .43})
        result = await handle.done
        cached = w.latest
        fresh = await w.fresh_frame(result["end_s"])
        with pytest.raises(TimeoutError):
            await w.fresh_frame(b.clock.now() + 10., timeout_s=.3)
        await w.stop()
        await b.close()
        return result["end_s"], cached.stamp_s, fresh.stamp_s
    end, cached, fresh = run(main())
    assert cached <= end + 1e-9 and fresh > end
    assert fresh - end <= .1 + 1e-6


def test_generation_fence_rejects_stale_work():
    fence = GenerationFence()
    g0 = fence.generation
    assert fence.bump("obstacle", 1.) == 1
    assert not fence.current(g0) and fence.current(1)
    with pytest.raises(StaleGeneration):
        fence.check(g0, "trajectory")
    assert fence.log == [{"generation": 1, "reason": "obstacle", "stamp_s": 1.}]


def test_preempt_bumps_generation_before_stop_and_records_latency():
    async def main():
        b = MockBackend(stop_delay_s=.04)
        await b.start()
        fence = GenerationFence()
        await b.clock.sleep(.5)
        handle = await b.execute({"skill": "walk_to", "seconds": 5.})
        await b.clock.sleep(.3)
        hazard_stamp = b.clock.now() - .1          # the frame that showed the hazard
        seen = {}
        stop = b.stop

        async def stop_and_check():
            seen["generation_at_stop"] = fence.generation
            return await stop()
        b.stop = stop_and_check
        interrupt = await preempt(fence, b, "obstacle", hazard_stamp)
        result = await handle.done
        await b.close()
        return interrupt, result, seen, hazard_stamp
    interrupt, result, seen, stamp = run(main())
    assert seen["generation_at_stop"] == 1 == interrupt.generation
    assert result["status"] == "aborted"
    assert interrupt.stop_ack_s >= interrupt.stop_sent_s
    assert interrupt.interrupt_latency_ms == pytest.approx((interrupt.stop_ack_s - stamp) * 1e3)
    assert interrupt.interrupt_latency_ms >= 140. - 1e-6       # 100 ms detection + 40 ms stop
    assert interrupt.stop_wall_ms >= 0.


def test_reflex_runs_at_50hz_while_the_planner_waits_on_a_slow_grounder():
    async def main():
        b = MockBackend()
        await b.start()
        fence = GenerationFence()
        reflex = ReflexLoop(b.read_state, b.clock, fence, 50.)
        reflex.start()

        async def slow_grounder():
            await b.clock.sleep(1.5)
            return "detections"
        done, value = await wait_first(b.clock, slow_grounder(), 5.)
        await reflex.stop()
        await b.close()
        return done, value, reflex.stats()
    done, value, stats = run(main())
    assert done and value == "detections"
    assert stats["ticks"] >= 74 and stats["max_gap_ms"] <= 20. + 1e-6


def test_reflex_slip_arrest_and_stale_setpoint_rejection():
    async def main():
        b = MockBackend()
        await b.start()
        fence = GenerationFence()
        servoed = []
        arrests = []
        reflex = ReflexLoop(b.read_state, b.clock, fence, 50., servo=lambda s, v: servoed.append(v),
                            guards=[SlipArrest()], on_hazard=lambda h, s: (b.squeeze(), arrests.append(h)))
        assert reflex.set_setpoint(0, "reach A")
        reflex.start()
        b.state.update(holding=True, tactile_N=np.array([4., 2.5, 2.5, 0, 0, 1.]))
        await b.clock.sleep(.2)
        t_slip = b.clock.now()
        b.state["tactile_N"] = np.array([1.5, .8, .8, 0, 0, .3])
        await b.clock.sleep(.06)
        fence.bump("target_shift")
        rejected = not reflex.set_setpoint(0, "stale reach")
        count = len(servoed)
        await b.clock.sleep(.1)
        await reflex.stop()
        await b.close()
        return arrests, t_slip, rejected, servoed, count, reflex.stats(), b.squeezed
    arrests, t_slip, rejected, servoed, count, stats, squeezed = run(main())
    assert len(arrests) == 1 and arrests[0].kind == "slip" and squeezed == 1
    assert arrests[0].stamp_s - t_slip <= .02 + 1e-6           # within one 50 Hz tick
    assert rejected and set(servoed) == {"reach A"} and len(servoed) == count   # nothing after the bump
    assert stats["stale_setpoints_rejected"] >= 2


def test_contact_arrest_only_while_not_holding():
    guard = ContactArrest(max_N=25.)
    assert guard({"time_s": 1., "tactile_N": np.array([30., 0.]), "holding": False}).kind == "contact"
    assert guard({"time_s": 1., "tactile_N": np.array([30., 0.]), "holding": True}) is None
    assert guard({"time_s": 1., "tactile_N": np.array([3., 0.]), "holding": False}) is None


def test_sim_clock_is_deterministic():
    async def main():
        clock = SimClock()
        order = []

        async def sleeper(name, dt):
            await clock.sleep(dt)
            order.append((name, round(clock.now(), 3)))

        tasks = [asyncio.ensure_future(sleeper(n, dt)) for n, dt in (("b", .05), ("a", .03), ("c", .05))]
        await asyncio.sleep(0)            # each sleeper registers its deadline at t = 0
        for _ in range(5):
            await clock.advance(.02)
        await asyncio.gather(*tasks)
        return order
    assert run(main()) == [("a", .04), ("b", .06), ("c", .06)]


def test_hazard_dataclass_shape():
    h = Hazard("obstacle", 1.5, {"distance_m": .8})
    assert h.kind == "obstacle" and h.detail["distance_m"] == .8


def test_rgb_gate_rebases_after_ego_motion():
    """A change seen after the camera turned (and came to rest) fires at once, not at the keepalive."""
    from camera_stream import ChangeGate, GateConfig
    from helpers import frame, scene
    eye = (1.7, 0., 1.2)
    gate = ChangeGate(GateConfig(keepalive_s=100., stride=1))
    gate.accept(frame(scene(), eye=eye, target=(2.5, -.3, .8), stamp=0.))
    turned = frame(scene(), eye=eye, target=(2.5, 0., .8), stamp=.2)
    decision = gate.check(turned)
    assert not decision.fire and decision.scores.get("rgb_rebased")   # moved camera, static scene
    still = frame(scene(), eye=eye, target=(2.5, 0., .8), stamp=.4)
    assert not gate.check(still).fire
    moved = frame(scene(obj_xy=(2.5, .15)), eye=eye, target=(2.5, 0., .8), stamp=.6)
    assert "rgb" in gate.check(moved).reasons
