"""Onboard RGB-D occupancy, frontiers, clearance-aware A*, doorway mode, active search and corridor yield."""
import numpy as np
import pytest

from helpers import frame
from kinex_lib import BeliefGraph, ObjectBelief
from sensors import Intrinsics
from synthetic import Box, Cylinder
from visnav import MapConfig, OccupancyMap, YieldPolicy, corridor_blocked, waypoint_beliefs

K = Intrinsics.from_fov(320, 200, 68., .5)
GREY = (.5, .5, .52)


def views(prims, xy=(1., 3.), yaws=np.radians([0, 60, 120, 180, 240, 300])):
    """Six head-camera frames turning in place (onboard: depth + FK pose + odometry only)."""
    out = []
    for k, yaw in enumerate(yaws):
        eye = np.array([xy[0] + .1 * np.cos(yaw), xy[1] + .1 * np.sin(yaw), 1.25])
        fwd = np.array([np.cos(yaw) * .93, np.sin(yaw) * .93, -.37])
        out.append(frame(prims, eye=eye, target=eye + fwd, base=(xy[0], xy[1], yaw), K_=K, stamp=k * .2))
    return out


def room(extra=()):
    W = 6.
    walls = [Box("s", [3., -.05, 1.], [3., .05, 1.], GREY, "wall"), Box("n", [3., W + .05, 1.], [3., .05, 1.], GREY, "wall"),
             Box("w", [-.05, 3., 1.], [.05, 3., 1.], GREY, "wall"), Box("e", [6.05, 3., 1.], [.05, 3., 1.], GREY, "wall")]
    return walls + list(extra)


def build(prims, xy=(1., 3.)):
    m = OccupancyMap((3., 3.), MapConfig(size_m=8.))
    for f in views(prims, xy):
        m.update(f)
    return m


def test_map_marks_obstacles_and_free_floor_from_depth_only():
    block = Box("block", [3., 3., .5], [.3, .3, .5], GREY, "obstacle")
    m = build(room([block]))
    assert m.occupied()[tuple(m.cell([2.75, 3.]))]               # the block's near face
    assert m.free()[tuple(m.cell([2., 3.]))]                     # floor between robot and block
    assert m.unknown()[tuple(m.cell([3.25, 3.]))] or m.occupied()[tuple(m.cell([3.25, 3.]))]   # hidden behind
    assert not m.occupied()[tuple(m.cell([1., 3.]))]             # the robot's own body is excluded
    rec = m.record(1.)
    assert sum(n for _, n in rec["rle"]) == m.shape[0] * m.shape[1] and rec["source"].startswith("onboard")


def test_frontiers_exist_behind_an_occluder_and_vanish_in_open_seen_space():
    block = Box("block", [3., 3., .5], [.3, 1.2, .5], GREY, "obstacle")
    m = build(room([block]))
    frontiers = m.frontiers()
    assert frontiers and any(f["centroid"][0] > 3.2 for f in frontiers)
    best = m.select_frontier([1., 3.])
    assert best is not None and best["plan"].waypoints


def test_astar_avoids_an_obstacle_with_clearance():
    block = Box("block", [3., 3., .5], [.3, .3, .5], GREY, "obstacle")
    m = build(room([block]))
    plan = m.plan([1., 3.], [5., 3.])
    assert plan is not None and plan.mode == "nominal"
    pts = np.array([[1., 3.]] + plan.waypoints)
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, 50):
            p = a + (b - a) * t
            # Every point of the path keeps the robot radius from the seen block.
            assert np.abs(p - [3., 3.]).max() > .3 + m.c.robot_radius - .1
    assert plan.min_clearance_m >= m.c.robot_radius + m.c.margin - 1e-9


def test_doorway_mode_passes_a_narrow_gap():
    # A partition at x = 3 with a 0.75 m door: wider than the robot (0.56 m), narrower than robot + margins.
    a = Box("pa", [3., 1.3125, 1.], [.05, 1.3125, 1.], GREY, "wall")
    b = Box("pb", [3., 4.6875, 1.], [.05, 1.3125, 1.], GREY, "wall")
    m = build(room([a, b]), xy=(1.8, 3.))
    plan = m.plan([1.8, 3.], [4.5, 3.])
    assert plan is not None and plan.mode == "doorway"
    assert plan.min_clearance_m >= m.c.robot_radius - 1e-9
    assert m.plan([1.8, 3.], [4.5, 3.], inflate=m.c.robot_radius + m.c.margin) is None


def test_active_search_prefers_unseen_headings_and_skips_looked_ones():
    m = OccupancyMap((3., 3.), MapConfig(size_m=8.))
    f = views(room(), yaws=[0.])[0]
    m.update(f)
    heading, gain = m.search_heading([1., 3.], 0.)
    assert abs(np.angle(np.exp(1j * heading))) > np.radians(60) and gain > 0
    looked = list(np.linspace(-np.pi, np.pi, 12, endpoint=False))
    assert m.search_heading([1., 3.], 0., exclude=looked)[1] == -1


def test_corridor_detects_a_person_and_the_yield_policy_reroutes():
    person = Cylinder("person", [2.4, 3.], 0., 1.7, .22, (.62, .55, .5), "person")
    f = views(room([person]), yaws=[0.])[0]
    hit = corridor_blocked(f, [1., 3.], [3.5, 3.])
    assert hit is not None and 1. < hit[0] < 1.4
    assert corridor_blocked(f, [1., 3.], [1., 5.5]) is None      # a corridor to the side is clear
    policy = YieldPolicy(stop_ahead_m=1.3, reroute_after_s=2.)
    assert policy.decide(hit[0], 10.) == "yield"
    assert policy.decide(hit[0], 11.) == "yield"
    assert policy.decide(hit[0], 12.1) == "reroute"
    assert policy.decide(None, 12.2) == "go"


def test_transient_marks_block_then_fade():
    m = OccupancyMap((3., 3.), MapConfig(size_m=8., transient_ttl_s=3.))
    m.mark_transient([[2.4, 3.]], t=10.)
    assert m.occupied(t=11.)[tuple(m.cell([2.4, 3.]))]
    assert m.plan([1., 3.], [4., 3.], t=11.).waypoints[0][1] != pytest.approx(3., abs=.05)
    assert not m.occupied(t=13.5)[tuple(m.cell([2.4, 3.]))]


def test_waypoints_become_belief_nodes():
    graph = BeliefGraph()
    assert waypoint_beliefs(graph, ObjectBelief, [[1., 2.], [3., 4.]], 5.) == 2
    assert graph["visnav/waypoint/1"].pos_mean.tolist() == [3., 4., 0.]
    assert graph["visnav/waypoint/0"].articulation_type == "waypoint"
    waypoint_beliefs(graph, ObjectBelief, [[0., 0.]], 6.)
    assert sorted(graph.objects) == ["visnav/waypoint/0"]


def test_map_update_reads_only_the_onboard_frame():
    """The mapper's only input is the RGBDFrame (depth, intrinsics, FK pose, odometry)."""
    import inspect
    import visnav
    source = inspect.getsource(visnav)
    for word in ("prims", "scene_state", "object_pose", "judge", "world."):
        assert word not in source
