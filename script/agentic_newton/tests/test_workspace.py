"""Exercise device state through the standalone evaluator."""
import asyncio
import json

import pytest

import run_eval
from habits.workspace import KinexWorkspace, ENTRY


def run(argv):
    return asyncio.run(run_eval.main(argv))


def test_persistent_workspace_promotes_and_reuses_a_habit(tmp_path):
    ws = tmp_path / "ws"
    records = run(["--tasks", "pick-place-local", "--mode", "kinex-async", "--seeds", "0-2", "--camera-scale", ".25",
                   "--persist-workspace", str(ws), "--out", str(tmp_path / "out"), "--run-id", "t"])
    before = [r["workspace"]["habit_before"] for r in records]
    after = [r["workspace"]["habit_after"] for r in records]
    assert [b["habit_status"] for b in before] == [None, "candidate", "active"]
    assert [a["habit_status_after"] for a in after] == ["candidate", "active", "active"]
    assert not before[0]["reused"] and before[1]["reused"] and before[2]["reused"]
    assert "search_offset_rad" in before[2]["params"]
    w = KinexWorkspace.persist(ws)
    snap = w.snapshot()
    habit, = snap["registry"]["habits"]
    assert habit["status"] == "active" and habit["entry"] == ENTRY and (w.kinex / ENTRY).exists()
    outcomes = w.outcomes()
    assert [o["held_out"] for o in outcomes] == [True, True] and all(o["outcome"] == "success" for o in outcomes)
    prior, = snap["priors"]["priors"]
    assert prior["version"] == 3 and len(prior["source_episodes"]) == 1
    # The task graph of the last episode is complete with evidence; the episode beliefs are its own.
    graph = snap["graph"]
    assert graph["task_id"].endswith("seed2-t") and all(n["status"] == "done" for n in graph["nodes"])
    keys = {b["key"] for b in snap["episode"]["beliefs"]}
    assert {"agentic.target_object", "agentic.target_mat", "visnav.occupancy"} <= keys
    summary = json.loads((tmp_path / "out" / "g1_eval_summary.json").read_text())
    assert summary["workspace"] == "persist"


def test_clean_workspaces_start_empty_every_episode(tmp_path):
    records = run(["--tasks", "pick-place-local", "--mode", "kinex-async", "--seeds", "0-1", "--camera-scale", ".25",
                   "--clean", "--out", str(tmp_path / "out"), "--run-id", "t"])
    dirs = {r["workspace"]["directory"] for r in records}
    assert len(dirs) == 2
    for r in records:
        assert r["workspace"]["habit_before"]["habit_status"] is None and not r["workspace"]["habit_before"]["reused"]
        assert r["workspace"]["habit_after"]["habit_status_after"] == "candidate"
        w = KinexWorkspace(r["workspace"]["directory"], persistent=False)
        assert w.outcomes() == [] and len(w.snapshot()["registry"]["habits"]) == 1


def test_failed_episode_does_not_register(tmp_path):
    from habits.workspace import ContinualLearner
    from robots import G1
    w = KinexWorkspace.clean(tmp_path, "w")
    learner = ContinualLearner(w, G1, "g1_newton/pick-place-local", "sync", 0, "pick_place_local-sync-seed0-x")
    begin = learner.begin([{"id": "a", "title": "A", "expected_evidence": "e"}], "objective")
    assert begin["habit_status"] is None
    end = learner.end({"executive_success": False, "beliefs": {}, "occupancy": None, "stages": [],
                       "grounder_calls": 1, "found_offset_rad": None})
    assert end["habit_status_after"] is None and w.snapshot()["registry"]["habits"] == []


def test_privileged_beliefs_are_refused_before_any_write(tmp_path):
    from habits.workspace import ContinualLearner
    from hardware import HardwareReadinessError
    from robots import G1
    w = KinexWorkspace.clean(tmp_path, "w")
    learner = ContinualLearner(w, G1, "g1_newton/pick-place-local", "sync", 0, "e")
    learner.begin([{"id": "a", "title": "A", "expected_evidence": "e"}], "objective")
    with pytest.raises(HardwareReadinessError):
        learner.end({"executive_success": True, "beliefs": {}, "stages": [], "grounder_calls": 1,
                     "found_offset_rad": None, "occupancy": {"rle": [], "scene_state": {"objects": {}}}})
    assert w.snapshot()["episode"]["beliefs"] == []


def test_same_scene_replay_is_not_held_out(tmp_path):
    """Exercise both writes and reloads with a fixed report, without a simulation."""
    from habits.workspace import ContinualLearner
    from robots import G1

    report = dict(executive_success=True, beliefs={}, stages=[dict(id="a", evidence={"distance_m": .01})],
                  grounder_calls=1, found_offset_rad=.2)
    for run in ("first", "replay"):
        ws = KinexWorkspace.persist(tmp_path)
        learner = ContinualLearner(ws, G1, "g1_newton/pick-place-local", "sync", 0, f"pick-sync-seed0-{run}")
        start = learner.begin([dict(id="a", title="A", expected_evidence="distance")], "objective")
        if run == "replay":
            assert start["params"]["search_offset_rad"] == .2
        assert learner.end(report)["habit_status_after"] == "candidate"
        assert ws.snapshot()["graph"]["nodes"][0]["status"] == "done"
    assert [o["held_out"] for o in ws.outcomes()] == [False]
