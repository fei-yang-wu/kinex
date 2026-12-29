"""The shared executive on the synthetic stand-in: the sync vs kinex-async A/B, generation fencing, the
fresh-frame invariant and the 50 Hz fast path. Deterministic (simulated clock, seeded worlds), CPU only."""
import asyncio
import json

import numpy as np
import pytest

from grounding import OfflineGrounder
from habits.backends import KeyframeHook, SyntheticBackend
from habits.executive import ExecConfig, Executive
from hardware import violations


def episode(task, mode, seed=1, slip=None, keyframes=None, latency=.35):
    async def main():
        b = SyntheticBackend(task, seed, camera_scale=.25, slip_after_pick_s=slip)
        await b.start()
        try:
            ex = Executive(b, OfflineGrounder(b.clock, latency), ExecConfig(mode=mode), keyframes)
            report = await ex.run(task)
            return report, await b.judge(), b
        finally:
            await b.close()
    return asyncio.run(main())


@pytest.fixture(scope="module")
def moving():
    return {m: episode("g1_newton/async-moving-target", m) for m in ("sync", "kinex-async")}


@pytest.fixture(scope="module")
def obstacle():
    return {m: episode("g1_newton/async-dynamic-obstacle", m) for m in ("sync", "kinex-async")}


def test_moving_target_ab(moving):
    (sync, sync_judge, _), (live, live_judge, b) = moving["sync"], moving["kinex-async"]
    assert "pad_shift" in sync_judge["events"] and "pad_shift" in live_judge["events"]
    assert not sync_judge["passed"] and sync_judge["target_error_m"] > .4       # placed at the stale pad
    assert live_judge["passed"] and live_judge["target_error_m"] < .08
    interrupt, = live["interrupts"]
    assert interrupt["reason"] == "target_shift" and interrupt["generation"] == 1 == live["generation"]
    # The barge-in happens before the release: hazard frame, then grounding latency, then the stop.
    assert interrupt["hazard_stamp_s"] >= live_judge["events"]["pad_shift"]["t0"]
    assert 350. <= interrupt["interrupt_latency_ms"] < 1500.
    assert interrupt["stop_ack_s"] < live_judge["events"]["pad_shift"]["t0"] + 1.9
    assert b.stop_calls == 1 and sync["interrupts"] == []


def test_dynamic_obstacle_ab(obstacle):
    (sync, sync_judge, _), (live, live_judge, _) = obstacle["sync"], obstacle["kinex-async"]
    assert sync_judge["peak_contact_N"]["person"] > 50.
    assert live_judge["peak_contact_N"]["person"] == 0.
    assert live_judge["passed"]
    reasons = [i["reason"] for i in live["interrupts"]]
    assert "obstacle" in reasons
    kinds = [e["kind"] for e in live["events"]]
    assert "yield" in kinds and ("reroute" in kinds or "corridor_clear" in kinds)


def test_fresh_frame_invariant_holds_after_every_action(moving, obstacle):
    for report, _, _ in [*moving.values(), *obstacle.values()]:
        rows = report["fresh_frame_invariant"]
        assert rows["all_ok"] and rows["checks"] >= len(report["actions"])
        ends = sorted(a["end_s"] for a in report["actions"])
        frames = [r["frame_s"] for r in report["fresh_frame_invariant"]["rows"]]
        # Every action end is followed by a fresh frame before the next decision.
        for a in report["actions"]:
            later = [f for f in frames if f > a["end_s"]]
            assert later or a["end_s"] == ends[-1]


def test_stale_generation_actions_are_marked_preempted(moving):
    live, _, _ = moving["kinex-async"]
    preempted = [a for a in live["actions"] if a["preempted"]]
    assert len(preempted) == 1 and preempted[0]["skill"] == "place" and preempted[0]["generation"] == 0
    assert all(a["generation"] == 1 for a in live["actions"] if a["start_s"] > preempted[0]["end_s"])


def test_gating_saves_grounder_calls_and_the_reflex_keeps_50hz(moving):
    live, _, _ = moving["kinex-async"]
    w = live["watcher"]
    assert w["gate_skipped"] > 3 * w["gate_fired"]
    assert live["reflex"]["max_gap_ms"] <= 20. + 1e-6 and live["reflex"]["rate_hz"] == 50.


def test_slip_is_arrested_only_by_the_async_fast_path():
    task = "g1_newton/locomanip-room-transfer"
    sync, sync_judge, _ = episode(task, "sync", seed=0, slip=3.)
    live, live_judge, _ = episode(task, "kinex-async", seed=0, slip=3.)
    assert sync_judge["dropped"] and not sync["executive_success"]
    assert live["slip_arrests"] == 1 and not live_judge["dropped"] and live_judge["passed"]


def test_reports_and_beliefs_carry_no_privileged_state(moving):
    for report, _, _ in moving.values():
        assert not violations(report["beliefs"]) and not violations(report["belief_trace"])
        assert not violations(report["occupancy"]) and not violations(report["stages"])
        json.dumps(report, default=float)


def test_keyframe_requests_for_the_live_phase(tmp_path):
    hook = KeyframeHook(tmp_path, (64, 96))
    report, _, _ = episode("g1_newton/async-moving-target", "kinex-async", keyframes=hook)
    hook.write()
    rows = json.loads((tmp_path / "keyframes.json").read_text())
    events = [r["event"] for r in rows]
    assert {"pick", "place", "preempt", "episode_end"} <= set(events)
    assert all(64 <= r["rtpt_steps"] <= 96 and r["tone"] == "agx" for r in rows)
    preview = np.load(tmp_path / rows[0]["preview"])
    assert preview["rgb"].dtype == np.uint8 and preview["depth"].ndim == 2


def test_delegated_and_vega_plans():
    report, judge, _ = episode("vega_wuji/press-button", "kinex-async", seed=0)
    assert report["plan"] == "primitive" and judge["passed"]
    assert [a["skill"] for a in report["actions"]] == ["reach_pose", "press_until_click", "home"]
    report, judge, _ = episode("g1_newton/drawer-open-pick", "sync", seed=0)
    assert report["plan"] == "delegated" and judge["passed"]
    assert report["actions"][0]["skill"] == "drawer_open_pick"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        Executive(None, None, ExecConfig(mode="fast"))


def test_a_grasped_object_moving_with_the_hand_does_not_preempt_its_pick():
    """Live g1 finding: the object rises with the hand during its own pick; that shift is the grasp."""
    class Touch:
        def __init__(self, n):
            self.n = n

        def read_state(self):
            return {"holding": False, "tactile_N": np.full(12, self.n)}

    ex = Executive.__new__(Executive)
    ex.c = ExecConfig()
    ex.inflight = (0, {"skill": "pick", "target": "target_object"}, None)
    ex.b = Touch(0.)
    assert not ex._manipulating("target_object")          # moved before contact: a moved target
    ex.b = Touch(5.)
    assert ex._manipulating("target_object")              # in the hand
    ex.b = Touch(0.)
    assert ex._manipulating("target_object")              # latched for the rest of the action
    ex.inflight = (0, {"skill": "place", "target": "target_mat"}, None)
    assert not ex._manipulating("target_mat")


def test_a_missing_target_colour_fails_instead_of_guessing():
    class Blank:
        instruction = "carry it over there"
    ex = Executive.__new__(Executive)
    ex.b = Blank()
    with pytest.raises(ValueError):
        ex.colour()


def test_the_episode_budget_is_robot_time_and_its_end_stops_the_robot():
    async def main():
        b = SyntheticBackend("g1_newton/async-moving-target", 1, camera_scale=.25)
        await b.start()
        stops = []
        real_stop = b.stop

        async def stop():
            stops.append(await b.now())
            return await real_stop()
        b.stop = stop
        try:
            ex = Executive(b, OfflineGrounder(b.clock, .35), ExecConfig(mode="kinex-async", episode_timeout_s=8.))
            return await ex.run("g1_newton/async-moving-target"), stops
        finally:
            await b.close()
    report, stops = asyncio.run(main())
    assert report["message"] == "episode timeout"
    assert 8. <= report["duration_s"] < 10. and len(stops) == 1
