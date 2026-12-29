"""No simulator or hardware. Exercise the exact implementations loaded by device hosts."""
import pytest

from experimental.devices import belief, execution, geometry, habit, planner, task_graph
from experimental.provision import provision


def test_provision_is_scoped(tmp_path):
    workspace = tmp_path / ".kinex"
    (workspace / "devices/arm").mkdir(parents=True)
    profile = workspace / "devices/arm/profile.yaml"
    profile.write_text("existing robot")
    provision(workspace, 81)
    with pytest.raises(FileExistsError):
        provision(workspace, 81)
    assert profile.read_text() == "existing robot"
    assert (workspace / "lib/belief/graph.py").is_file()
    assert (workspace / "skills/task-graph/SKILL.md").is_file()
    assert (workspace / "skills/plan-motion/SKILL.md").is_file()


def test_partial_install_offers_only_available_services(tmp_path):
    workspace = tmp_path / ".kinex"
    provision(workspace, 81, names=["belief"])
    assert [p.name for p in (workspace / "skills").iterdir()] == ["belief-memory"]
    assert [p.name for p in (workspace / "lib").iterdir()] == ["belief"]


def test_installer_leaves_local_code_intact(tmp_path):
    workspace = tmp_path / ".kinex"
    local = workspace / "lib/belief/__init__.py"
    local.parent.mkdir(parents=True)
    local.write_text("existing library")
    with pytest.raises(FileExistsError):
        provision(workspace, 81)
    assert not (workspace / "devices").exists()
    assert local.read_text() == "existing library"


def test_belief_precision_and_reset(tmp_path):
    b = belief.Device(tmp_path)
    sample = dict(key="box", kind="env", stamp_s=1, value={"xyz": [1, 2, 3]},
                  source="rgbd", confidence=.9, ttl_s=1)
    b.upsert(sample, 0)
    assert b.inspect()["beliefs"] == []
    with pytest.raises(ValueError, match="revision"):
        b.reset_episode(0, "ep")
    with pytest.raises(ValueError):
        b.upsert(dict(sample, confidence=2), 1)
    with pytest.raises(ValueError):
        b.upsert(dict(sample, value=float("nan")), 1)
    assert b.inspect()["episode_revision"] == 1
    prior = dict(id="offset", domain="pick", applies_when="holding", prior_data={"turn": .1},
                 source_episodes=["a"], confidence=.5, tags=["carry"])
    b.save_prior(prior, 0)
    b.reset_episode(1, "ep")
    assert b.query_priors(tags=["carry"])["priors"][0]["version"] == 1
    b.demote_prior("offset", 1, "drift")
    assert b.query_priors()["priors"] == []


def test_workflow_promotion_and_conflicting_writers(tmp_path):
    h = habit.Device(tmp_path)
    entry = dict(id="h", name="carry", domain="pick", entry="kinex.lib.carry.run",
                 required_capabilities=["reach"], source_episodes=["a"], applies_when="held")
    with pytest.raises(ValueError):
        h.register(dict(entry, entry="../escape"), 0)
    h.register(entry, 0)
    with h.registry.update(1):
        with pytest.raises(FileExistsError):
            habit.Device(tmp_path).register(entry, 1)
    outcome = dict(habit_id="h", version=1, outcome="success", held_out=True, episode_id="a", stamp_s=2)
    with pytest.raises(ValueError):
        h.record_outcome(outcome, 0)
    h.record_outcome(dict(outcome, episode_id="b"), 0)
    h.promote("h", 2)
    assert h.match(available_capabilities=[])["habits"] == []
    assert h.match(available_capabilities=["reach"])["habits"][0]["status"] == "active"
    h.register(entry, 3)
    with pytest.raises(ValueError):
        h.promote("h", 4)
    assert not h.match()["habits"]


def task(*ids):
    nodes = [dict(id=name, title=name, expected_evidence="observed", depends_on=list(ids[i-1:i]) if i else [])
             for i, name in enumerate(ids)]
    return dict(task_id="ep", nodes=nodes)


def test_task_dependencies_and_invalidation(tmp_path):
    g = task_graph.Device(tmp_path)
    loop = task("a", "b")
    loop["nodes"][0]["depends_on"] = ["b"]
    with pytest.raises(ValueError):
        g.save(loop, 0)
    with pytest.raises(ValueError):
        g.save(task("a", "a"), 0)
    g.save(task("a", "b"), 0)
    with pytest.raises(ValueError):
        g.record_evidence("b", "moved", 1)
    assert g.record_evidence("a", "held", 1)["ready_nodes"] == ["b"]
    g.record_evidence("b", {"measured": True}, 2)
    changed = g.update_node("a", 3, invariants=["upright"])
    assert all(n["status"] == "stale" and "evidence" not in n for n in changed["nodes"])
    with pytest.raises(ValueError, match="reopen"):
        g.record_evidence("a", "late", 4)


@pytest.fixture
def stack(tmp_path):
    belief.Device(tmp_path).reset_episode(0, "ep")
    g = geometry.Device(tmp_path)
    graph = task_graph.Device(tmp_path)
    graph.save(task("carry", "release"), 0)
    g.observe("ep", "odom", 1, dict(min_m=[-2,-2,0], max_m=[2,2,2]),
              {"post": dict(min_m=[-.05,-.1,.5], max_m=[.05,.1,1.5])}, 0)
    return g, planner.Device(tmp_path), execution.Device(tmp_path)


def test_episode_reset_invalidates_old_geometry_even_with_same_name(stack, tmp_path):
    g, p, _ = stack
    belief.Device(tmp_path).reset_episode(1, "ep")
    with pytest.raises(ValueError, match="stale"):
        p.snapshot()
    with pytest.raises(ValueError, match="stale"):
        g.collision(1, [[-1,0,1],[1,0,1]], [.1]*3)
    g.observe("ep", "odom", 0, g.snapshot()["observed"], {}, 1)
    assert p.snapshot()["context"]["scene_revision"] == 2


def test_swept_collision_and_unknown_space(stack):
    g, p, e = stack
    start, end = [-1,.15,1], [1,.15,1]
    candidates = {"direct": [start, end], "outside": [start, [0,2,1], end]}
    token = p.snapshot()["context"]
    rejected = p.plan(token, "carry", candidates, [.1]*3, 0)
    assert rejected["selected"] is None
    assert rejected["scores"]["direct"]["collisions"] == [dict(segment=0, obstacle="post")]
    assert rejected["scores"]["outside"]["unknown"]
    with pytest.raises(ValueError):
        e.submit(1, token, start, .05)
    with pytest.raises(ValueError):
        p.plan(token, "release", candidates, [.01]*3, 1)
    assert g.collision(1, [start, end], [.01]*3)["feasible"]


@pytest.mark.parametrize("change", ["intent", "observation", "episode", "new_plan", "stop"])
def test_fence_inflight_segment(stack, tmp_path, change):
    g, p, e = stack
    token = p.snapshot()["context"]
    path = [[-1,0,1], [0,1,1], [1,0,1]]
    p.plan(token, "carry", {"around":path}, [.1]*3, 0)
    e.submit(1, token, path[0], .02)
    if change == "intent":
        task_graph.Device(tmp_path).invalidate(1, node_id="carry")
    if change == "observation":
        belief.Device(tmp_path).invalidate(1, key="box")
    if change == "episode":
        belief.Device(tmp_path).reset_episode(1, "next")
        g.observe("next", "odom", 0, g.snapshot()["observed"], {}, 1)
    if change == "new_plan":
        p.plan(token, "carry", {"around":path}, [.1]*3, 1)
    if change == "stop":
        e.stop()
    with pytest.raises(ValueError):
        e.observe(1, path[1])
    assert e.inspect()["active"] is None
    with pytest.raises(ValueError):
        e.submit(1, token, path[0], .02)


def test_one_prefix_and_measured_error(stack):
    _, p, e = stack
    token = p.snapshot()["context"]
    path = [[-1,0,1],[0,1,1],[1,0,1]]
    p.plan(token, "carry", {"avoid":path}, [.1]*3, 0)
    with pytest.raises(ValueError):
        e.submit(1, token, [1,0,1], .01)
    assert e.submit(1, token, path[0], .01)["active"]["segment_m"] == path[:2]
    assert e.observe(1, [0,.9,1])["event"] == "deviated"
    with pytest.raises(ValueError):
        e.observe(1, path[1])


def test_support_clearance_is_explicit_and_cannot_replace_a_volume(stack):
    geometry, planner, execution = stack
    centre = [0, 0, .80]
    geometry.observe_support("ep", "odom", 2, 1, centre, .25)
    assert "observed" not in geometry.snapshot()
    path = [[0, -.14, .89], [0, 0, .875]]
    radii = [.025, .025, .04]
    token = planner.snapshot()["context"]
    with pytest.raises(ValueError, match="scope"):
        planner.plan(token, "carry", {"direct": path}, radii, 0)
    paths = dict(direct=path, dipping=[path[0], [0, -.07, .82], path[1]],
                 unknown=[path[0], [.30, 0, .89], path[1]])
    plan = planner.plan(token, "carry", paths, radii, 0, scope="support_clearance")
    assert plan["selected"] == "direct"
    assert plan["scores"]["dipping"]["collisions"]
    assert plan["scores"]["unknown"]["unknown"]
    assert plan["scores"]["direct"]["min_clearance_m"] == pytest.approx(.035)
    with pytest.raises(ValueError, match="scope"):
        execution.submit(1, token, path[0], .04)
    assert execution.submit(1, token, path[0], .04, scope="support_clearance")["active"]
    geometry.observe("ep", "odom", 3, dict(min_m=[-1,-1,0], max_m=[1,1,2]), {}, 2)
    assert "centre_m" not in geometry.snapshot()
    with pytest.raises(ValueError, match="stale"):
        execution.observe(1, path[1])


BASE_LIMITS = dict(radius_m=.18, forward_m_s=.4, lateral_m_s=.3, yaw_rad_s=.48, max_step_m=.55,
                   max_turn_rad=.80, settle_s=.4)


def ground(g, start, yaw=0., occupied=None):
    old = g.snapshot()
    return g.observe_ground("ep", "odom", old["stamp_s"]+1, old["revision"], start, yaw, .1, occupied or [])


def base_plan(p, goal, yaw=0., limits=BASE_LIMITS):
    token = p.snapshot()
    return p.plan_base(token["context"], "carry", token["revision"], goal, yaw, limits)


def reserve_base(e, plan, start, yaw=0.):
    return e.submit(plan["revision"], plan["context"], [*start, 0], .09, "ground_returns", yaw, .12)


def test_plan_uses_lateral_capability_and_replans_from_measured_pose(stack):
    g, p, e = stack
    ground(g, [0., 0.])
    target = [.03, -.51]
    old = base_plan(p, target, limits=dict(BASE_LIMITS, lateral_m_s=0.))
    assert old["command"]["gait"] == "turn" and old["command"]["yaw_rad"] == pytest.approx(-.80)
    plan = base_plan(p, target)
    assert plan["selected"] == "lateral_first"
    assert plan["scores"]["direct"]["nominal_s"] > plan["scores"]["lateral_first"]["nominal_s"]
    assert plan["command"] == dict(gait="right", end_xy_m=pytest.approx([0., -.51]), yaw_rad=0.)
    with pytest.raises(ValueError, match="start yaw"):
        reserve_base(e, plan, [0., 0.], .5)
    assert reserve_base(e, plan, [0., 0.])["active"]["command"] == plan["command"]
    actual = [.02, -.31]
    observed = e.observe(plan["revision"], [*actual, 0.], .01)
    assert observed["event"] == "deviated"
    ground(g, actual, .01)
    corrected = base_plan(p, target)
    assert corrected["points_m"][0] == [*actual, 0.]
    assert corrected["command"]["end_xy_m"] == pytest.approx([.02, -.51])
    assert corrected["context"]["scene_revision"] > plan["context"]["scene_revision"]


def test_obstacle_changes_order_and_all_blocked_prevents_submit(stack):
    g, p, e = stack
    ground(g, [0., 0.], occupied=[[.5, .5], [0., .5]])
    plan = base_plan(p, [1., 1.])
    assert plan["selected"] == "forward_first"
    assert not plan["scores"]["direct"]["feasible"] and not plan["scores"]["lateral_first"]["feasible"]
    assert plan["command"]["end_xy_m"] == pytest.approx([.55, 0])
    assert reserve_base(e, plan, [0., 0.])["active"]["segment_m"] == [[0., 0., 0.], [.55, 0., 0.]]
    ground(g, [0., 0.], occupied=[[.5, .5], [0., .5], [.5, 0.]])
    with pytest.raises(ValueError, match="stale"):
        e.observe(plan["revision"], [.55, 0., 0.], 0.)
    blocked = base_plan(p, [1., 1.])
    assert blocked["selected"] is None and blocked["command"] is None
    with pytest.raises(ValueError, match="no feasible"):
        reserve_base(e, blocked, [0., 0.])
    with pytest.raises(ValueError, match="cannot certify"):
        g.collision(g.snapshot()["revision"], [[0, 0, 0], [1, 1, 0]], [.1]*3)


def test_heading_wrap_turn_and_yaw_feedback(stack):
    g, p, e = stack
    ground(g, [0., 0.], 3.13)
    at_goal = base_plan(p, [0., 0.], -3.13)
    assert at_goal["command"] is None and at_goal["selected"] == "face"
    with pytest.raises(ValueError, match="no motion"):
        reserve_base(e, at_goal, [0., 0.], 3.13)
    plan = base_plan(p, [0., 0.], -2.8)
    assert plan["command"]["gait"] == "turn"
    reserve_base(e, plan, [0., 0.], -3.13)
    assert e.observe(plan["revision"], [0., 0., 0.], 3.13)["event"] == "deviated"


def test_base_scope_and_limits(stack):
    g, p, e = stack
    with pytest.raises(ValueError, match="scope"):
        base_plan(p, [1., 1.])
    ground(g, [0., 0.])
    with pytest.raises(ValueError, match="finite"):
        base_plan(p, [0., float('nan')])
    with pytest.raises(ValueError, match="limits"):
        base_plan(p, [0., 1.], limits=dict(BASE_LIMITS, radius_m=0))
    plan = base_plan(p, [0., 1.])
    assert plan["command"]["gait"] == "left" and plan["unseen_space_unresolved"]
    assert plan["command"]["end_xy_m"] == pytest.approx([0., .55])
    with pytest.raises(ValueError, match="scope"):
        e.submit(plan["revision"], plan["context"], [0., 0., 0.], .1)


def test_departure_clears_inherited_margin_without_turning(stack):
    g, p, e = stack
    ground(g, [0., 0.], occupied=[[-.18, 0.], [-.18, .1]])
    plan = base_plan(p, [1., .2], .2)
    step = plan["scores"]["depart"]["steps"][0]
    assert plan["selected"] == "depart" and not plan["scores"]["direct"]["feasible"]
    assert step["separating"] and step["clearance_m"] < 0 < step["exit_clearance_m"]
    command = reserve_base(e, plan, [0., 0.])["active"]["command"]
    assert command == dict(gait="forward", end_xy_m=[.55, 0.], yaw_rad=0.)
    assert e.observe(plan["revision"], [.53, 0., 0.], .01)["event"] == "reached"
    ground(g, [.53, 0.], .01, occupied=[[-.18, 0.]])
    assert "depart" not in base_plan(p, [1., .2], .2)["scores"]


@pytest.mark.parametrize("points,goal", [
    ([[.18, 0.]], [1., 0.]),                        # obstacle ahead
    ([[-.18, 0.], [.02, .18]], [1., 0.]),          # one of two overlaps gets worse
    ([[-.10, 0.]], [.09, 0.]),                     # prefix too short to exit
    ([[-.18, 0.], [.28, 0.]], [1., 0.]),           # new obstacle inside the step
    ([[-.18, 0.], [.9, 0.]], [1.2, 0.]),           # remaining route still blocked
    ([[-.18, 0.]], [0., 0.]),                      # in-place turn
    ([[-.01, 0.]], [1., 0.]),                      # occupied cell at base centre
])
def test_departure_does_not_bypass_obstacles(stack, points, goal):
    g, p, _ = stack
    ground(g, [0., 0.], occupied=points)
    plan = base_plan(p, goal, .5)
    assert plan["selected"] is None and plan["command"] is None


def test_small_overshoot_has_checked_lateral_and_reverse_options(stack):
    g, p, e = stack
    ground(g, [0., 0.])
    limits = dict(BASE_LIMITS, radius_m=.40, backward_m_s=.22)
    goal = [-.074, -.492]
    previous = base_plan(p, goal)
    assert previous["command"]["gait"] == "turn"
    plan = base_plan(p, goal, limits=limits)
    assert plan["command"]["gait"] == "right"
    assert [s["gait"] for s in plan["scores"]["lateral_first"]["steps"]] == ["right", "backward"]
    ground(g, [0., -.49])
    plan = base_plan(p, [-.11, -.49], limits=limits)
    assert plan["command"]["gait"] == "backward"
    assert reserve_base(e, plan, [0., -.49])["active"]["command"] == plan["command"]
    ground(g, [0., -.49], occupied=[[-.5, -.49]])
    blocked = base_plan(p, [-.11, -.49], limits=limits)
    assert not blocked["scores"]["reverse"]["feasible"]
    assert blocked["command"] is None


def test_running_heading_adjustment_is_opt_in_and_does_not_skip_final_alignment(stack):
    g, p, _ = stack
    ground(g, [0., 0.], yaw=.16)
    limits = dict(BASE_LIMITS, lateral_m_s=0.)
    assert base_plan(p, [.45, 0.], limits=limits)["command"]["gait"] == "turn"
    limits["forward_steer_rad"] = .20
    assert base_plan(p, [.45, 0.], limits=limits)["command"]["gait"] == "forward"
    assert base_plan(p, [.02, 0.], limits=limits)["command"]["gait"] == "turn"
    ground(g, [0., 0.], yaw=.32)
    assert base_plan(p, [.45, 0.], limits=limits)["command"]["gait"] == "turn"


def test_perception_requires_fresh_same_episode_confirmation(tmp_path):
    from experimental.devices import perception

    b = belief.Device(tmp_path)
    b.reset_episode(0, "ep")
    ref = dict(centre_m=[2., 0., .8], pixels=150, tick=0, revision=1, face=0.)
    b.upsert(dict(key="surface", value=ref, frame="world", kind="env", source="rgbd",
                  stamp_s=10., confidence=.8), 1)
    tracker = perception.Device(tmp_path)
    def record(tick, y):
        obs = dict(ref, centre_m=[2., y, .8], tick=tick, revision=tick)
        return tracker.observe("ep", "surface", obs, 1, tick)["status"]
    assert record(10, .3) == "candidate"
    assert record(25, .5) == "candidate"
    with pytest.raises(ValueError):
        tracker.confirmed("ep", "surface", 1, 25)
    assert record(40, .51) == "confirmed"
    assert tracker.confirmed("ep", "surface", 1, 40)["revision"] == 40
    with pytest.raises(ValueError):
        record(39, .51)
    with pytest.raises(ValueError):
        tracker.confirmed("ep", "surface", 1, 46)
    assert record(55, .9) == "unresolved"
    b.reset_episode(2, "next")
    with pytest.raises(ValueError):
        record(70, .5)


def test_departure_can_reverse_only_when_clear_and_supported(stack):
    g, p, e = stack
    limits = dict(BASE_LIMITS, backward_m_s=.22)
    ground(g, [0., 0.], occupied=[[.18, 0.]])
    goal = [-.4, -.3]
    assert base_plan(p, goal, .25)["command"] is None
    plan = base_plan(p, goal, .25, limits)
    assert plan["selected"] == "depart_side"
    assert reserve_base(e, plan, [0., 0.])["active"]["command"] == dict(
        gait="backward", end_xy_m=[-.4, 0.], yaw_rad=0.)
    e.cancel(plan["revision"], "test")
    ground(g, [0., 0.], occupied=[[.18, 0.], [-.30, 0.]])
    assert base_plan(p, goal, .25, limits)["command"] is None
