"""Kinex Async placement guard replay with deterministic RGB-D support and tactile events."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from grounding import Detection, backproject_box, localize
from habits.backends import SyntheticBackend
from habits.executive import Executive
from helpers import frame
from kinex_lib import DispatchedGoalSnapshot


def planar(stamp):
    f = frame([], stamp=stamp)
    # Constant optical depth represents a horizontal mat only with a downward camera.
    f.T_world_cam[:3, :3] = np.diag([1., -1., -1.])
    f.depth.fill(1.)
    return f


FULL = [100, 100, 900, 900]


@pytest.mark.parametrize("box", [[8, 100, 900, 900], [100, 8, 900, 900],
                                 [100, 100, 992, 900], [100, 100, 900, 992], FULL])
def test_partial_covariance(box):
    f = planar(1.)
    _, raw, n = backproject_box(f, box)
    _, cov, count = localize(f, Detection("mat", box, truncated=box == FULL))
    assert count == n and np.all(np.linalg.eigvalsh(cov - raw) > 0)


def test_tactile_fragments_then_full_shift(monkeypatch):
    async def replay():
        key = "target_mat"
        full = Detection("mat", FULL)
        edge = Detection("mat", [100, 0, 900, 200])
        partial = Detection("mat", FULL, truncated=True)
        samples = [(full, 3000), (edge, 190), (partial, 8381), (full, 77),
                   (edge, 6), (edge, 21), (full, 283), (full, 8381)]
        backend = SyntheticBackend("g1_newton/async-moving-target", 1)
        grounder = AsyncMock(side_effect=[[d] for d, _ in samples])
        ex = Executive(backend, SimpleNamespace(ground=grounder))
        ex.watch_query = (key, "mat", 0.)
        ex.inflight = (0, {"skill": "place", "target": key}, None)
        ex._preempt = AsyncMock()

        def fix(f, detection, **kwargs):
            return np.array([.18 if f.stamp_s > 1 else 0., 0., .86]), np.eye(3) * .0001, samples[f.seq][1], dict(depth_modes=1, occlusion_ratio=0.)

        monkeypatch.setattr("habits.executive.localize", fix)
        frames = [frame([], stamp=i + 1, seq=i) for i in range(len(samples))]
        await ex.ground(frames[0], key, "mat")
        node = ex.graph[key]
        ex.active_goal = DispatchedGoalSnapshot("g", "place", key, tuple(node.pos_mean), None, node.revision, 1.)
        initial = node.pos_cov_3x3.copy()
        events = [SimpleNamespace(frame=f, decision=SimpleNamespace(reasons=["tactile"])) for f in frames[1:]]
        ex.watcher.next_event = AsyncMock(side_effect=events[:-1])
        with pytest.raises(StopAsyncIteration):
            await ex._grounding_worker()
        ex._preempt.assert_not_awaited()
        np.testing.assert_array_equal(node.pos_mean, [0., 0., .86])
        np.testing.assert_array_equal(node.pos_cov_3x3, initial)
        assert node.last_seen_t == 1.
        assert sum(e["kind"] == "low_quality_shift" for e in ex.ep.events) == 6
        ex.watcher.next_event = AsyncMock(side_effect=events[-1:])
        with pytest.raises(StopAsyncIteration):
            await ex._grounding_worker()
        ex._preempt.assert_awaited_once()
        assert ex._preempt.await_args.args[0] == "target_shift"
        assert node.pos_mean[0] == .18 and ex.ep.belief_trace[-1]["action"] == "reset"

    asyncio.run(replay())


def test_clipped_first_look_and_stale_results_cannot_commit():
    async def replay():
        key = "target_mat"
        full = Detection("mat", FULL)
        backend = SyntheticBackend("g1_newton/async-moving-target", 1)

        async def detect(f, query):
            if f.stamp_s == 1:
                return [Detection("mat", FULL, truncated=True)]
            if f.stamp_s == 3:
                ex.fence.bump("stop")
            return [full]

        ex = Executive(backend, SimpleNamespace(ground=detect))
        assert await ex.ground(planar(1), key, "mat") is None
        assert key not in ex.graph.objects
        assert await ex.ground(planar(2), key, "mat") is not None
        for stamp in (2, 1.5, 3):
            assert await ex.ground(planar(stamp), key, "mat") is None
        assert len(ex.ep.belief_trace) == 1 and ex.graph[key].last_seen_t == 2
        assert ex.ep.fenced == 1

    asyncio.run(replay())


def test_find_consumes_belief_resolved_by_async_worker():
    async def replay():
        from kinex_lib import ObjectBelief
        from visnav import OccupancyMap

        key = "target_mat"
        backend = SyntheticBackend("g1_newton/async-moving-target", 1)
        ex = Executive(backend, SimpleNamespace(ground=AsyncMock(return_value=[])))
        ex.map = OccupancyMap([0., 0.])
        t_frame = [0]

        async def next_fresh():
            t_frame[0] += 1
            return planar(float(t_frame[0]))

        async def fake_act(goal, target=None):
            node = ObjectBelief(key, np.array([5.38, 4.23, 0.86]), np.eye(3) * 0.001)
            node.last_seen_t = float(t_frame[0]) + 0.2
            ex.graph.add(node)
            return {"success": True, "preempted": False}

        ex.fresh = next_fresh
        ex.act = fake_act
        xyz, looks = await ex.find(key, "teal mat", rounds=1)
        assert xyz is not None and looks == 1
        np.testing.assert_allclose(xyz, [5.38, 4.23, 0.86])
        assert any(e["kind"] == "found" and e.get("source") == "async_belief" for e in ex.ep.events)

    asyncio.run(replay())


def test_map_update_excludes_held_object_when_carrying():
    from kinex_lib import ObjectBelief
    from visnav import OccupancyMap

    backend = SyntheticBackend("g1_newton/async-moving-target", 1)
    ex = Executive(backend, SimpleNamespace(ground=AsyncMock(return_value=[])))
    ex.map = OccupancyMap([0., 0.])
    held = ObjectBelief("target_object", np.array([1.0, 0.0, 0.9]), np.eye(3) * 0.001)
    held.contact_confirmed = True
    ex.graph.add(held)

    f = planar(1.)
    # Inject dense points 0.55 m ahead of pelvis (simulating held arm + cylinder at ~0.55 m < 0.75 m).
    pts = f.points(1)
    h, w, _ = pts.shape
    cy, cx = h // 2, w // 2
    f.depth[cy - 10 : cy + 10, cx - 10 : cx + 10] = 0.55
    ex._update_map(f)
    plan = ex.map.plan([0., 0.], [2.5, 0.], t=1.0)
    assert plan is not None and len(plan.waypoints) >= 1


def test_find_centers_toward_truncated_detection():
    async def replay():
        from visnav import OccupancyMap

        key = "target_mat"
        backend = SyntheticBackend("g1_newton/async-moving-target", 1)
        ex = Executive(backend, SimpleNamespace(ground=AsyncMock(return_value=[])))
        ex.map = OccupancyMap([0., 0.])
        yaws = []

        async def next_fresh():
            return planar(2.0 if not yaws else 3.0)

        async def fake_ground(frame, k, q, along=0.):
            if not yaws:
                ex._last_truncated[k] = (float(frame.stamp_s), np.array([0., 4., 0.85]))
                return None
            return np.array([0., 4., 0.85])

        async def fake_act(goal, target=None):
            if goal.get("skill") == "turn_to":
                yaws.append(goal["yaw"])
            return {"success": True, "preempted": False}

        ex.fresh = next_fresh
        ex.ground = fake_ground
        ex.act = fake_act
        xyz, looks = await ex.find(key, "teal mat", rounds=1)
        assert xyz is not None and looks == 2
        assert abs(yaws[0] - np.pi / 2) < 1e-6
        assert any(e["kind"] == "center_truncated" for e in ex.ep.events)

    asyncio.run(replay())


def test_live_video_recorder_writes_valid_mp4(tmp_path):
    import subprocess
    from video_recorder import LiveEpisodeVideoRecorder

    rec = LiveEpisodeVideoRecorder(tmp_path, "seed0", fps=5, scale_size=(320, 200), title="Test")
    for i in range(5):
        f = frame([], stamp=float(i) * 0.2)
        hud = {
            "stamp_s": float(i) * 0.2,
            "generation": 0,
            "phase": "pick",
            "peak_n": 12.5,
            "grounder_label": "gpt-6.3-astra (low)",
            "calls": i + 1,
            "interrupts": 0,
            "rejected": 0,
            "beliefs": {"target_object": [1.0, 2.0, 0.9]},
            "vlm_vis": {"key": "target_object", "box": [200, 300, 500, 600], "label": "yellow cylinder",
                        "pixels": 400, "accepted": True, "stamp_s": float(i) * 0.2},
        }
        rec.record(f, hud)
    meta = rec.close()
    assert meta["frames"] == 10
    assert (tmp_path / "seed0_onboard.mp4").is_file()
    assert (tmp_path / "seed0_vlm_hud.mp4").is_file()
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
         str(tmp_path / "seed0_vlm_hud.mp4")],
        text=True,
    ).strip()
    assert out == "320,200"
