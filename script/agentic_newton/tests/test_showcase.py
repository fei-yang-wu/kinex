"""Exercise the recorder without launching a simulator or querying a model."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import render_showcase_videos as video


def test_trace_precedes_video_sampling(tmp_path):
    records = [dict(sim_t=i / 50., xform=np.full((2, 4, 4), i, np.float32), phase="walk")
               for i in range(14)]
    renderer = SimpleNamespace(paths=["robot", "camera"], folder=tmp_path)
    sim = SimpleNamespace(steps=13, renderer=renderer, task="move", seed=0)
    archive = tmp_path / "poses.npz"
    video._archive_g1(archive, sim, records)
    assert [r["sim_t"] for r in video._video_samples(records, 6)] == [0, .12, .24, .26]
    assert len(video._video_samples(records[:-1], 6)) == 3
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["xforms"][:, 0, 0, 0], np.arange(14))
        np.testing.assert_allclose(np.diff(data["times_s"]), .02)
        assert data["paths"].tolist() == renderer.paths
    with pytest.raises(ValueError, match="missing G1"):
        video._archive_g1(archive, sim, records[::2])


def test_head_review_uses_exact_sample_times():
    frames = [dict(sim_t=t, xform=np.eye(4) * i) for i, t in enumerate([0, .12, .16])]
    calls, matrices = [], []

    def render(name, steps, delta_time):
        calls.append((name, steps, delta_time))
        return {"HdrColor": np.zeros((10, 16, 3), dtype=np.uint8)}

    renderer = SimpleNamespace(xform=SimpleNamespace(write=matrices.append), render=render)
    video._replay_head(renderer, SimpleNamespace(agx_display=lambda x: x), frames)
    assert [name for name, _, _ in calls] == ["camera_head"] * 3
    assert [dt for _, _, dt in calls] == pytest.approx([0., .12, .04])
    assert [pose[0, 0] for pose in matrices] == [0, 1, 2]
    assert all(f["head_rgba"].size == (368, 230) for f in frames)


def test_carry_review_matches_post_step_poses(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(video.__file__).parent / "regression"))
    from audit_carry import recorded_ankles

    paths = ["/World/Objects/target_object", "/World/Robot/pelvis",
             "/World/Robot/right_ankle_roll_link", "/World/Robot/left_ankle_roll_link"]
    transforms = np.zeros((3, 4, 4, 4))
    transforms[:, :, 3, 1] = np.arange(12).reshape(3, 4)
    archive = tmp_path / "trace.npz"
    np.savez(archive, paths=paths, xforms=transforms, times_s=[0, .02, .04])
    log = [dict(cylinder=[0, y, 0], base=[0, y+1, 0, .4]) for y in (4, 8)]
    ankles = recorded_ankles(archive, log)
    assert ankles["left"][:, 1].tolist() == [7, 11]
    assert ankles["right"][:, 1].tolist() == [6, 10]
    with pytest.raises(ValueError, match="spectator base mismatch"):
        recorded_ankles(archive, log[::-1])
    log[0]["cylinder"][0] = .01
    with pytest.raises(ValueError, match="spectator cylinder mismatch"):
        recorded_ankles(archive, log)
    with pytest.raises(ValueError, match="invalid 50 Hz"):
        recorded_ankles(archive, log[:1])


def test_redirect_requires_reserved_gait_without_a_hold(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(video.__file__).parent / "regression"))
    from audit_fresh import handoff

    xyz = np.tile(np.eye(4), (13, 1, 1, 1))
    xyz[:, 0, 3, 0] = np.arange(13) * .02
    phases = ["base forward"] * 6 + ["base right"] * 7

    def verify():
        np.savez(tmp_path / "fresh_third_person_trace.npz", paths=["/World/Robot/pelvis"],
                 xforms=xyz, phases=phases)
        return handoff(tmp_path, motion, [dict(revision=2, outcome="cancelled")],
                       dict(tick=1), dict(end=90), update)

    update = dict(event="walk_update", revision=3, tick=5, wall_ms=100,
                  xy=[.12, 0.], in_motion=True)
    new = dict(event="base_command", revision=3, plan_revision=4, tick=5,
               command=dict(gait="right"), wall_ms=120)
    motion = [dict(event="base_command", plan_revision=2), update, new]
    assert verify()["continuous"]
    phases[6] = "stand hold"
    assert not verify()["continuous"]
    new["tick"] += 1
    assert verify() is None


def test_whole_sole_clearance_accounts_for_tilt():
    import numpy as np
    from audit_carry import sole_clearance

    frame = np.tile(np.eye(4), (3, 1, 1))
    frame[:, 3, 2] = [.035, .055, .055]
    frame[2, :3, :3] = [[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]]
    np.testing.assert_allclose(sole_clearance(frame), [0., .02, -.046], atol=1e-9)


def test_redirect_timing_distinguishes_reply_from_expiry():
    from audit_fresh import redirect_timing

    events = [dict(event="redirect_expired", request_tick=10, tick=30, wall_ms=500)]
    result = dict(model="test", begin=100, end=525)
    assert redirect_timing(events, 11, result) is None
    timing = redirect_timing(events, 10, result)
    assert timing["component"] == "coding_agent"
    assert timing["status"] == "late_reply"
    assert timing["reply_minus_expiry_ms"] == 25
    result["end"] = 490
    assert redirect_timing(events, 10, result)["status"] == "expired_cause_unknown"


def test_local_replan_requires_motion_before_reply(tmp_path):
    from audit_fresh import local_updates

    def plan(rev):
        return dict(request=dict(stage="base_plan"), result=dict(command=True, plan=dict(
            revision=rev, goal_xy_m=[0., rev*.4], command=dict(gait="right" if rev == 2 else "forward", end_xy_m=[0., -.4]),
            context=dict(intent_revision=3, belief_revision=rev, scene_revision=rev))))
    decision = dict(request=dict(stage="decide", observation=dict(tick=10, walk_in_flight=True)),
                    result=dict(begin=100, end=300))
    calls = [plan(1), plan(2), decision,
             dict(request=dict(stage="track", observation=dict(revision=5)), result=dict(status="confirmed")),
             dict(request=dict(stage="publish_track", new_revision=5), result=dict(belief_revision=2))]
    events = [dict(event="local_replan", tick=10, request_tick=10, wall_ms=127, revision=5,
                   graph_revision=3, belief_revision=2, cancelled_plan=1),
              dict(event="base_command", plan_revision=2, tick=10, wall_ms=150, revision=5, xy=[0., 0.]),
              dict(event="walk_sample", tick=16, wall_ms=250, revision=5, xy=[0., -.08])]
    def verified():
        return local_updates(tmp_path, calls, events, [dict(revision=1, outcome="cancelled")])[0]
    phases = ["base forward"]*11 + ["base right"]*7
    np.savez(tmp_path/"fresh_third_person_trace.npz", phases=phases)
    assert verified()["adapted_during_inference"]
    events[-1]["xy"] = [0., .08]
    assert not verified()["adapted_during_inference"]
    events[-1]["xy"] = [0., -.08]
    decision["result"]["end"] = 240
    assert not verified()["adapted_during_inference"]
    decision["result"]["end"] = 300
    phases[12] = "stand hold"
    np.savez(tmp_path/"fresh_third_person_trace.npz", phases=phases)
    assert not verified()["adapted_during_inference"]
