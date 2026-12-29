"""CPU regressions for role-aware RGB-D grounding and Kinex Async dispatch."""
import asyncio
from dataclasses import FrozenInstanceError
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from grounding import Detection, OfflineGrounder, backproject_box, localize, observe
from habits.backends import RosBackend, SyntheticBackend
from habits.executive import ExecConfig, Executive
from hardware import violations
from helpers import frame
from planner import GraphPlanner, parse_fetch_place_goal
from kinex_lib import BeliefEdge, BeliefGraph, DispatchedGoalSnapshot, EntityBelief, ObjectBelief

BOX = [100, 100, 900, 900]
MAT = "target_mat"
OBJ = "target_object"


def plane(height, stamp=1., fraction=0.):
    f = frame([], stamp=stamp)
    f.T_world_cam[:3, :3] = np.diag([1., -1., -1.])
    f.T_world_cam[:3, 3] = [0., 0., 2.]
    f.depth.fill(2. - height)
    if fraction:
        width = int(f.K.width * .64 * fraction)
        start = (f.K.width - width) // 2
        f.depth[:, start:start + width] = 2. - 1.02
    return f


def executive():
    backend = SyntheticBackend("g1_newton/async-moving-target", 1)
    return Executive(backend, SimpleNamespace(ground=AsyncMock(return_value=[Detection("mat", BOX)])))


def test_entities_relations_and_preconditions():
    assert EntityBelief is ObjectBelief
    graph = BeliefGraph()
    graph.add(EntityBelief(OBJ, [0, 0, 1], .01))
    graph.add(EntityBelief(MAT, [1, 0, .89], .01, role="support_surface", affordances={"support"}))
    assert graph.check_preconditions("pick", OBJ) == (True, [])
    assert not graph.check_preconditions("place", MAT)[0]
    graph[OBJ].retention_state = "confirmed"
    assert graph.check_preconditions("place", MAT) == (True, [])
    graph[MAT].occlusion_ratio = .35
    assert not graph.check_preconditions("place", MAT)[0]
    graph.add_edge(BeliefEdge(OBJ, "held_by", "right"))
    edge = BeliefEdge(OBJ, "held_by", "right", {"contact": True})
    graph.add_edge(edge)
    graph.add_edge(BeliefEdge(MAT, "supported_by", "table_0"))
    assert graph.edges_for("right") == graph.edges_for(OBJ) == [edge]
    summary = json.loads(json.dumps(graph.to_planner_summary()))
    assert summary["entities"][MAT]["affordances"] == ["support"]
    assert summary["relations"][0]["meta"]["contact"]
    assert summary["summary_flags"] == ["target_mat_occluded"]
    graph.remove_edges(rel="held_by")
    assert len(graph.edges) == 1 and not graph.edges_for(OBJ)


@pytest.mark.parametrize("fraction", [.40, .70])
def test_hand_above_mat(fraction):
    f = plane(.89, fraction=fraction)
    xyz, cov, n, info = localize(f, Detection("mat", BOX), role="support_surface",
                                surface_z_prior=.89, return_info=True)
    assert xyz[2] == pytest.approx(.89)
    assert info["depth_modes"] == 2 and info["support_px"] == n
    assert info["occlusion_ratio"] == pytest.approx(fraction, abs=.03)
    assert np.all(cov.diagonal() > .008 ** 2)
    assert backproject_box(f, BOX)[0][2] == pytest.approx(1.02)


def test_elevated_support_overrides_prior():
    xyz, cov, _, info = backproject_box(plane(1.15), BOX, role="support_surface",
                                        surface_z_prior=.89, return_info=True)
    assert xyz[2] == pytest.approx(1.15)
    assert info["depth_modes"] == 1 and info["occlusion_ratio"] == 0
    assert np.all(cov.diagonal() >= .008 ** 2)


def test_revisions_and_axis_tolerances():
    graph = BeliefGraph()
    observe(graph, ObjectBelief, MAT, [0, 0, 0], .01, 1.)
    snap = DispatchedGoalSnapshot("g", "place", MAT, (0., 0., 0.), None, 1, 1.)
    with pytest.raises(FrozenInstanceError):
        snap.face = 2.
    assert graph.observe_visual(MAT, [0, 0, 0], .01, 2.)
    for x, z, invalid in [(.15, .05, False), (.151, 0., True), (.115, .132, True)]:
        observe(graph, ObjectBelief, MAT, [x, 0., z], np.eye(3), graph[MAT].last_seen_t + 1, .001)
        check = graph.validate_active_goal(snap)
        assert check["invalidated"] is invalid
        assert check["total_err_m"] == pytest.approx(np.hypot(x, z))
    assert observe(graph, ObjectBelief, MAT, [4, 0, 0], .01, 1., .15)["action"] == "rejected"
    assert graph[MAT].revision == 5 and graph[MAT].last_seen_t == 5.


def test_foreground_vertical_correction_preempts_and_clears_snapshot():
    async def replay():
        ex = executive()
        await ex.ground(plane(1.022, 244.6), MAT, "mat")
        done = asyncio.get_running_loop().create_future()
        ex.b.execute = AsyncMock(return_value=SimpleNamespace(start_s=245., done=done))
        ex.b.now = AsyncMock(return_value=251.)
        ex._preempt = AsyncMock()
        goal = dict(skill="place", xyz=ex.graph[MAT].pos_mean.tolist(), face=0.)
        task = asyncio.create_task(ex.act(goal, MAT))
        await asyncio.sleep(0)
        assert ex.active_goal.belief_revision == 1
        assert await ex.ground(plane(.89, 249., .4), MAT, "mat") is None
        corrected = plane(.89, 250.8)
        corrected.T_world_cam[:2, 3] = (ex.graph[MAT].pos_mean[:2] + [.115, 0.]
                                              - backproject_box(corrected, BOX)[0][:2])
        await ex.ground(corrected, MAT, "mat")
        reason, _, _, detail = ex._preempt.await_args.args
        assert reason == "target_shift"
        assert detail["vert_err_m"] == pytest.approx(.132)
        assert detail["horiz_err_m"] == pytest.approx(.115)
        assert await ex.ground(plane(1.15, 250.), MAT, "mat") is None
        ex._preempt.assert_awaited_once()
        done.set_result({"success": False})
        await task
        assert ex.active_goal is None

    asyncio.run(replay())


def test_clutter_rotates_reach_without_reacting_to_table_or_target():
    pts = np.array([[0., 0., 1.], [.10, -.04, .89], [.12, .05, 1.]])
    f = SimpleNamespace(points=lambda: pts)
    assert Executive._clear_reach_face(f, [0., 0., .95], .89, 0.) == -.25
    pts[-1, 2] = .89
    assert Executive._clear_reach_face(f, [0., 0., .95], .89, 0.) == 0.


def test_retention_and_support_transitions():
    async def run():
        ex = executive()
        obj = EntityBelief(OBJ, [0, 0, 1], .01)
        ex.graph.add(obj)
        ex.graph.add(EntityBelief(MAT, [0, 1, .89], .01, role="support_surface"))
        ex.graph.add_edge(BeliefEdge(OBJ, "supported_by", "table_0"))
        ex.b.now = AsyncMock(return_value=1.)
        ex.b.squeeze = lambda: None

        async def action(skill, message="ok"):
            done = asyncio.get_running_loop().create_future()
            done.set_result(dict(success=message == "ok", message=message))
            ex.b.execute = AsyncMock(return_value=SimpleNamespace(start_s=0., done=done))
            return await ex.act(dict(skill=skill, xyz=[0., 0., 1.]))

        await action("pick")
        assert obj.retention_state == "confirmed" and obj.held_by == "right"
        assert BeliefEdge(OBJ, "held_by", "right") in ex.graph.edges_for(OBJ)
        assert BeliefEdge("robot/hand_right", "holding", OBJ, {"retention_state": "confirmed"}) in ex.graph.edges
        ex._on_reflex(SimpleNamespace(kind="slip", detail={}), {})
        assert ex.graph["robot/hand_right"].effector_state == "slipping"
        assert obj.retention_state == "uncertain" and not ex.graph.check_preconditions("place", MAT)[0]
        await action("walk_to", "OBJECT_LOST")
        assert obj.retention_state == "lost" and obj.held_by is None and not ex.graph.edges_for(OBJ)
        await action("pick")
        await action("place")
        assert obj.retention_state == "free" and not obj.contact_confirmed
        assert ex.graph.edges_for(OBJ) == [BeliefEdge(OBJ, "supported_by", MAT)]

    asyncio.run(run())


def test_rejected_final_views_never_dispatch_cached_mat():
    async def run():
        ex = executive()
        ex.b.instruction = "pick red block and place on teal mat"
        xyz = np.array(ex.b.read_state()["robot"]["base"]["position_m"])
        ex.graph.add(EntityBelief(OBJ, xyz, .01))
        ex.graph.add(EntityBelief(MAT, [*xyz[:2], 1.15], .01, role="support_surface"))
        ex.find = AsyncMock(return_value=(np.zeros(3), 1))
        ex.approach = AsyncMock(return_value=True)
        frames = [plane(.89, t) for t in range(1, 5)]
        for f in frames:
            f.base_pose[:2] = xyz[:2]
        ex.fresh = AsyncMock(side_effect=frames)
        ex.watcher.fresh_frame = AsyncMock()
        ex.ground = AsyncMock(side_effect=[xyz, None, None])
        ex.act = AsyncMock(return_value={"success": True})
        result = await ex.fetch_place()
        assert result["message"] == "no fresh clear mat observation"
        assert ex.ground.await_count == 3
        ex.act.assert_awaited_once()
        assert ex.act.await_args.args[0]["skill"] == "pick"

    asyncio.run(run())


def test_repeat_views_preserve_systematic_uncertainty_and_reject_late_frames():
    async def run():
        ex = executive()
        for t in range(1, 5):
            assert await ex.ground(plane(.89, t), MAT, "mat") is not None
        node = ex.graph[MAT]
        assert np.all(node.pos_cov_3x3.diagonal() >= .008 ** 2)
        assert await ex.ground(plane(.89, 6, .45), MAT, "mat") is None
        assert await ex.ground(plane(1.15, 5), MAT, "mat") is None
        assert node.revision == 4 and node.last_seen_t == 4

    asyncio.run(run())


def pose(x, y, z):
    return {"position_m": [x, y, z], "orientation_xyzw": [0., 0., 0., 1.]}


def test_embodiment_sync_and_ray_occlusion():
    graph = BeliefGraph()
    graph.add(EntityBelief(OBJ, [.4, 0., 1.], .01, held_by="right", retention_state="confirmed"))
    graph.add(EntityBelief(MAT, [.85, 0., 1.], .01, role="support_surface"))
    hands = {"right": dict(pose(.425, .1, 1.), opposed_contact=True, grip_normal_N=8., finger_closure=.7),
             "left": pose(.3, -.3, 1.)}
    graph.update_robot_embodiment(1., base_pose=pose(0., 0., .8), camera_pose=pose(0., 0., 1.),
                                  hands=hands, phase="carry")
    base, camera, right, left = "robot/base", "robot/camera_head", "robot/hand_right", "robot/hand_left"
    assert graph[base].role == "robot_base" and graph[camera].role == "robot_sensor"
    assert graph[right].role == graph[left].role == "robot_effector"
    assert graph[right].effector_state == "holding" and graph[left].effector_state == "free"
    for key in (camera, right, left):
        assert BeliefEdge(key, "mounted_on", base) in graph.edges
    assert BeliefEdge(right, "holding", OBJ, {"retention_state": "confirmed"}) in graph.edges
    assert BeliefEdge(base, "within_reach", MAT, {"dist_m": .85}) in graph.edges
    assert graph.sync_occlusion_edges(MAT) == [right]
    assert BeliefEdge(right, "occludes", MAT, {"perp_dist_m": .1, "along_frac": .5}) in graph.edges
    hand = graph.to_planner_summary()["entities"][right]
    assert hand["grip_normal_N"] == 8. and hand["finger_closure"] == .7 and hand["opposed_contact"]
    assert hand["phase"] == "carry" and hand["observed_valid"]
    graph[OBJ].retention_state = "uncertain"
    graph.update_robot_embodiment(2., hands={"right": pose(1., 0., 1.)})
    assert graph[right].effector_state == "slipping"
    assert graph.sync_occlusion_edges(MAT) == []
    graph[OBJ].retention_state = "free"
    graph.update_robot_embodiment(3., base_pose=pose(-2., 0., .8))
    assert not any(e.rel in ("within_reach", "holding", "occludes") for e in graph.edges)
    assert len(graph.edges) == 3


def test_ros_and_synthetic_share_only_whitelisted_fk_and_contact_fields():
    backend = executive().b
    state = backend.sim.robot_state()
    ros = RosBackend.__new__(RosBackend)
    ros.spec, ros._state = backend.spec, state
    assert ros.read_state()["robot"] == backend.read_state()["robot"]
    state["tactile_left"] = dict(state["tactile"], wrist_pose=pose(1., 2., 3.),
                                 digits={"one": {"q_rad": -.4}, "two": {"q_rad": 2.}}, opposed_contact=True)
    state["tactile_left"]["wrist_pose"]["extra"] = 42
    for zone in state["tactile_left"]["zones"].values():
        zone["normal_N"] = 2.
    left = ros.read_state()["robot"]["hands"]["left"]
    assert left == dict(pose(1., 2., 3.), finger_closure=.5, opposed_contact=True,
                        grip_normal_N=2. * len(state["tactile_left"]["zones"]))


def test_fk_mask_rejects_dominant_hand_without_prior_and_reports_fallback():
    f = plane(.89)
    box = [380, 420, 620, 580]
    f.depth[41:59, 71:89] = .98
    baseline, _, original_n = backproject_box(f, box, role="support_surface")
    assert baseline[2] == pytest.approx(1.02)
    spheres = [([0., 0., 1.02], .16)]
    xyz, _, n, info = backproject_box(f, box, role="support_surface", exclude_spheres=spheres, return_info=True)
    assert xyz[2] == pytest.approx(.89)
    assert info["self_masked_px"] > n
    masked_px, ratio = info["self_masked_px"], info["occlusion_ratio"]
    _, _, count, info = localize(f, Detection("mat", box), role="support_surface",
                                 exclude_spheres=[([0., 0., 1.], 1.)], return_info=True)
    assert count == original_n and info["occlusion_ratio"] == 1.
    assert ratio == pytest.approx(masked_px / info["self_masked_px"])


def test_graph_planner_decisions_and_reacquisition():
    planner = GraphPlanner()
    goal = parse_fetch_place_goal("Pick the green cylinder and put it on the teal mat")
    assert goal.target_query == "green cylinder" and goal.destination_query == "teal mat"
    graph = BeliefGraph()
    graph.update_robot_embodiment(1., base_pose=pose(0., 0., .8))

    def decide(**kwargs):
        return planner.decide(goal, graph, **kwargs)

    assert decide().action == "find"
    observe(graph, EntityBelief, OBJ, [1., 0., 1.], .01, 1.)
    assert decide().action == "approach"
    graph.update_robot_embodiment(2., base_pose=pose(.5, 0., .8))
    assert decide().action == "pick"
    assert decide(pick_attempts=2).reason == "pick_attempts_exhausted"
    graph.mark_unobserved(OBJ)
    assert not graph[OBJ].observed_valid and not graph.edges_for(OBJ)
    assert decide(reacquire_attempts=1).action == "find"
    assert decide(reacquire_attempts=2).reason == "target_object_lost"
    observe(graph, EntityBelief, OBJ, [1.1, 0., 1.], .01, 2., .01)
    assert graph[OBJ].observed_valid
    graph.mark_unobserved(OBJ)
    assert graph.observe_visual(OBJ, [1.1, 0., 1.], .01, 3.) and graph[OBJ].observed_valid
    graph.add_edge(BeliefEdge("robot/hand_left", "holding", OBJ))
    assert decide().target_key == MAT and decide().action == "find"
    graph.add(EntityBelief(MAT, [.8, 0., .9], .01, role="support_surface", occlusion_ratio=.8))
    assert decide().action == "approach"
    graph[OBJ].retention_state = "confirmed"
    graph.update_robot_embodiment(4.)
    assert decide().action == "reobserve"
    graph[MAT].occlusion_ratio = 0.
    assert decide().action == "place"
    assert decide(place_attempts=3).reason == "place_attempts_exhausted"
    graph.add_edge(BeliefEdge(OBJ, "placed_on", MAT))
    assert decide(place_attempts=3).action == "done"


@pytest.mark.parametrize("disappear", [False, True])
def test_synthetic_planning_loop_and_empty_air_guard(disappear):
    async def run():
        task = "g1_newton/pick-place-local"
        backend = SyntheticBackend(task, 1, camera_scale=.25)
        ex = Executive(backend, OfflineGrounder(backend.clock), ExecConfig(mode="sync"))
        real_act, real_ground = ex.act, ex.ground
        attempts = []

        async def act(goal, target=None):
            if goal["skill"] == "pick":
                attempts.append(goal)
                if disappear:
                    return {"success": False, "message": "GRASP_INSUFFICIENT_CONTACTS"}
            return await real_act(goal, target)

        async def ground(f, key, *args, **kwargs):
            if disappear and attempts and key == OBJ:
                return None
            return await real_ground(f, key, *args, **kwargs)

        ex.act, ex.ground = act, ground
        await backend.start()
        try:
            report = await ex.run(task)
        finally:
            await backend.close()
        trace = report["plan_trace"]
        summary = report["graph_summary"]
        assert not violations(summary)
        assert "robot/hand_right" in summary["entities"]
        assert len(attempts) == 1
        if disappear:
            assert not report["executive_success"] and report["message"] == "target_object_lost"
            assert [r["action"] for r in trace[-2:]] == ["find", "abort"]
            assert not summary["entities"][OBJ]["observed_valid"]
        else:
            assert report["executive_success"] and trace[-1]["action"] == "done"
            assert any(e["rel"] == "holding" for step in trace for e in step["edges"])
            assert any(e["rel"] == "placed_on" for e in summary["relations"])
            assert not any(e["rel"] == "holding" for e in summary["relations"])
            assert [s["id"] for s in report["stages"]] == [
                "perceive_object", "approach_object", "pick", "perceive_mat", "place"]

    asyncio.run(run())


def test_delayed_frame_masks_exposure_wrist_without_rewinding_robot():
    async def run():
        ex = executive()
        previous = ex.b.read_state()
        previous["robot"]["hands"]["right"].update(pose(0., 0., 1.02), opposed_contact=True)
        previous["time_s"] = 1.
        ex.b.read_state_at = lambda stamp: previous
        ex.graph.update_robot_embodiment(2., hands={"right": pose(1., 0., 1.)})
        ex.grounder.ground.return_value = [Detection("mat", [380, 420, 620, 580])]
        f = plane(.89)
        f.depth[41:59, 71:89] = .98
        assert await ex.ground(f, MAT, "mat") is None
        event = ex.ep.events[-1]
        assert event["reason"] == "occluded" and event["self_masked_px"] > 0
        assert event["candidate"][2] == pytest.approx(.89)
        np.testing.assert_array_equal(ex.graph["robot/hand_right"].pos_mean, [1., 0., 1.])

    asyncio.run(run())
