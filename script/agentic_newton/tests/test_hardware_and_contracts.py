"""Hardware readiness (no shear, no privileged state in observations, beliefs or habit inputs) and the
kinex-sim ROS/native contracts of both robots."""
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hardware import HardwareReadinessError, assert_hardware_ready, normal_tactile, onboard_observation, violations
from robots import G1, VEGA, ROBOTS, robot_of_task, select_tasks
from synthetic import SyntheticJudge, SyntheticRobot, make_world

SIM = Path(__file__).resolve().parents[4] / "kinex-sim" / "simulators"


@pytest.mark.parametrize("bad", [
    {"tactile": {"zones": {"thumb": {"normal_N": 1., "ft": [0, .1]}}}},
    {"tactile": {"shear_xyz": [1, 2]}},
    {"hand": [{"tangential_N": .3}]},
    {"friction_ratio": .4},
    {"scene_state": {}},
    {"objects": {"target_object": {"object_pose": [1, 2, 3]}}},
    {"privileged": True},
    {"gt_xyz": [1, 2, 3]},
    {"floorplan": "room.svg"},
    {"evaluation": {"sim_only": True, "passed": True}},
])
def test_shear_and_privileged_values_are_rejected(bad):
    assert violations(bad)
    with pytest.raises(HardwareReadinessError):
        assert_hardware_ready(bad, "habit input")


def test_onboard_values_pass():
    ok = {"xyz": [1, 2, 3], "cov_diag": [1e-4] * 3, "contact_confirmed": True,
          "tactile": {"zones": {"thumb": {"normal_N": 2., "cop_wrist_m": [.2, .06, 0.], "active": True}}}}
    assert assert_hardware_ready(ok) is ok


def test_onboard_observation_drops_what_the_robot_lacks():
    robot = SyntheticRobot(make_world("g1_newton/pick-place-local", 0))
    state = robot.robot_state()
    state["tactile"]["zones"]["thumb"]["ft"] = [.1, .2]                 # a simulator that leaks shear
    state["tactile"]["friction_ratio"] = .3
    state["scene_state"] = {"objects": {"target_object": [1, 2, 3]}}    # and privileged poses
    view = onboard_observation("g1", state)
    assert "scene_state" not in view and "friction_ratio" not in view["tactile"]
    assert set(view["tactile"]["zones"]["thumb"]) == {"normal_N", "cop_wrist_m", "active"}
    assert not violations(view)
    assert normal_tactile("g1", view).shape == (6,)


def test_vega_tactile_is_32_normal_channels():
    robot = SyntheticRobot(make_world("vega_wuji/press-button", 0))
    view = onboard_observation("vega", robot.robot_state())
    assert normal_tactile("vega", view).shape == (32,) and view["tactile"]["unit"] == "N"


def test_the_judge_is_marked_and_rejected_from_loops():
    robot = SyntheticRobot(make_world("g1_newton/pick-place-local", 0))
    verdict = SyntheticJudge(robot).measures()
    assert verdict["sim_only"] is True
    with pytest.raises(HardwareReadinessError):
        assert_hardware_ready({"prior": verdict})


@pytest.mark.parametrize("spec,folder", [(G1, "g1_newton"), (VEGA, "vega_wuji")])
def test_task_catalogs_match_kinex_sim(spec, folder):
    file = SIM / folder / "tasks.toml"
    if not file.exists():
        pytest.skip("kinex-sim checkout not present")
    catalog = tomllib.loads(file.read_text())["tasks"]
    assert {t["id"]: (t["native_task"], t["suite"]) for t in catalog} == spec.tasks
    assert len(spec.tasks) == {"g1": 14, "vega": 7}[spec.name]
    devices = tomllib.loads((SIM / folder / "simulator.toml").read_text())["devices"]
    assert set(devices) == {spec.name, *spec.cameras}


def test_intrinsics_match_the_published_camera_info():
    # g1_newton's ROS test pins fx of both cameras (tests/ros/test_g1_newton_ros.py).
    assert G1.cameras["camera_head"].fx == pytest.approx(296.51219, abs=1e-2)
    assert G1.cameras["camera_chest"].fx == pytest.approx(216.486, abs=1e-2)
    for spec in ROBOTS.values():
        for k in spec.cameras.values():
            assert k.cx == (k.width - 1) / 2 and k.cy == (k.height - 1) / 2


def test_goals_follow_the_execute_skill_contracts():
    assert G1.task_goal("g1_newton/async-moving-target", open_loop=True) == \
        {"skill": "async_moving_target", "finish": True, "open_loop": True}
    with pytest.raises(ValueError):
        G1.task_goal("g1_newton/pick-place-local", open_loop=True)
    assert G1.primitive_goal("walk_to", xy=np.array([1., 2.]), face=None) == {"skill": "walk_to", "xy": [1., 2.]}
    with pytest.raises(ValueError):
        G1.primitive_goal("walk_to", xyz=[1, 2, 3])
    with pytest.raises(ValueError):
        VEGA.primitive_goal("reach_pose", side="right", xyz=[0, 0, 1])          # xyzw missing
    assert VEGA.primitive_goal("press_until_click", side="right", click_N=2.5)["click_N"] == 2.5
    assert (G1.stop_service, VEGA.stop_service) == ("/g1/stop", "/vega/stop")
    assert (G1.action, VEGA.robot_state_service) == ("g1/execute_skill", "vega/robot_state")


def test_task_selection():
    assert select_tasks("g1", "async") == ["g1_newton/async-moving-target", "g1_newton/async-dynamic-obstacle"]
    assert len(select_tasks("g1", "visnav")) == 3 and len(select_tasks("vega", "all")) == 7
    assert robot_of_task("vega_wuji/cap-uncap") is VEGA
    with pytest.raises(KeyError):
        select_tasks("g1", "nothing")
