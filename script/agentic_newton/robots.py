"""ROS and native contracts of the two kinex-sim robots, read from (never imported from) kinex-sim.

g1_newton  (G1 + Inspire RH56DFTP, 14 tasks): devices g1, camera_head 640x400
           (fovy 68), camera_chest 424x240 (fovy 58). Services g1/robot_state,
           g1/stop (std_srvs/Trigger), world/judge (SIMULATION-ONLY). Action
           g1/execute_skill (custom_interfaces/action/Json, request = JSON):
           the task skill {skill: native_task, finish?, open_loop?} or a
           primitive look | pick | place | walk_to | turn_to | stand.
vega_wuji  (Vega 1U + two Wuji Hand 2.1, 7 desk tasks): devices vega,
           camera_head 640x360 (fovy 68), camera_chest 424x240 (fovy 78).
           Services vega/robot_state, vega/stop, world/judge. Action
           vega/execute_skill: the task skill {skill, finish?} or a primitive
           look | home | reach_pose | pre_grasp | tactile_close |
           press_until_click | hold.
"""
from dataclasses import dataclass

from sensors import Intrinsics

G1_TASKS = {
    "g1_newton/pick-place-local": ("pick_place_local", "wave1"),
    "g1_newton/locomanip-room-transfer": ("locomanip_room_transfer", "wave1"),
    "g1_newton/locomanip-multi-table": ("locomanip_multi_table", "locomanip"),
    "g1_newton/locomanip-clutter-pick": ("locomanip_clutter_pick", "locomanip"),
    "g1_newton/locomanip-bimanual-box": ("locomanip_bimanual_box", "locomanip"),
    "g1_newton/locomanip-bimanual-inspire": ("locomanip_bimanual_inspire", "locomanip"),
    "g1_newton/locomanip-shelf-height": ("locomanip_shelf_height", "locomanip"),
    "g1_newton/visnav-obstacle-slalom": ("visnav_obstacle_slalom", "visnav"),
    "g1_newton/visnav-search-and-fetch": ("visnav_search_and_fetch", "visnav"),
    "g1_newton/visnav-doorway-fetch": ("visnav_doorway_fetch", "visnav"),
    "g1_newton/async-moving-target": ("async_moving_target", "async"),
    "g1_newton/async-dynamic-obstacle": ("async_dynamic_obstacle", "async"),
    "g1_newton/push-button-then-fetch": ("push_button_then_fetch", "contact"),
    "g1_newton/drawer-open-pick": ("drawer_open_pick", "contact"),
}
VEGA_TASKS = {
    "vega_wuji/press-button": ("press_button", "desk"),
    "vega_wuji/shake-container": ("shake_container", "desk"),
    "vega_wuji/cap-uncap": ("cap_uncap", "desk"),
    "vega_wuji/push-drawer": ("push_drawer", "desk"),
    "vega_wuji/close-laptop": ("close_laptop", "desk"),
    "vega_wuji/place-inside": ("place_inside", "desk"),
    "vega_wuji/bimanual-rearrange": ("bimanual_rearrange", "bimanual"),
}
# Primitive name -> (required keys, optional keys).
G1_PRIMITIVES = {
    "look": ({"colour"}, {"shape"}),
    "pick": ({"xyz"}, {"face", "surface_z", "object_yaw"}),
    "place": ({"xyz"}, {"face"}),
    "walk_to": ({"xy"}, {"face"}),
    "turn_to": ({"yaw"}, set()),
    "stand": (set(), {"seconds"}),
}
VEGA_PRIMITIVES = {
    "look": (set(), set()),
    "home": (set(), {"seconds"}),
    "reach_pose": ({"side", "xyz", "xyzw"}, {"seconds"}),
    "pre_grasp": ({"side", "shape"}, {"seconds"}),
    "tactile_close": (set(), {"sides"}),
    "press_until_click": ({"side"}, {"direction", "click_N", "max_travel"}),
    "hold": (set(), {"seconds"}),
}


@dataclass(frozen=True)
class RobotSpec:
    name: str              # ROS device of the body: g1 | vega
    simulator: str
    cameras: dict
    tasks: dict
    primitives: dict
    mobile: bool

    @property
    def stop_service(self):
        return f"/{self.name}/stop"

    @property
    def robot_state_service(self):
        return f"{self.name}/robot_state"

    @property
    def action(self):
        return f"{self.name}/execute_skill"

    def native(self, task_id):
        if task_id not in self.tasks:
            raise KeyError(f"{task_id} is not a {self.simulator} task")
        return self.tasks[task_id][0]

    def suite(self, task_id):
        return self.tasks[task_id][1]

    def task_goal(self, task_id, finish=True, open_loop=False):
        """The execute_skill goal that runs the simulator's own task program."""
        goal = {"skill": self.native(task_id), "finish": bool(finish)}
        if open_loop:
            if self.native(task_id) != "async_moving_target":
                raise ValueError("open_loop exists only for g1_newton/async-moving-target")
            goal["open_loop"] = True
        return goal

    def primitive_goal(self, skill, **params):
        """A validated primitive goal: exactly the keys the backend reads, JSON values only."""
        if skill not in self.primitives:
            raise ValueError(f"{self.name} has no primitive {skill}; expected one of {sorted(self.primitives)}")
        required, optional = self.primitives[skill]
        params = {k: v for k, v in params.items() if v is not None}
        missing, extra = required - set(params), set(params) - required - optional - {"finish"}
        if missing or extra:
            raise ValueError(f"{self.name}/{skill}: missing {sorted(missing)}, unexpected {sorted(extra)}")
        return {"skill": skill, **{k: _json(v) for k, v in params.items()}}


def _json(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


G1 = RobotSpec("g1", "g1_newton",
               {"camera_head": Intrinsics.from_fov(640, 400, 68., pixel_offset=.5),
                "camera_chest": Intrinsics.from_fov(424, 240, 58., pixel_offset=.5)},
               G1_TASKS, G1_PRIMITIVES, mobile=True)
VEGA = RobotSpec("vega", "vega_wuji",
                 {"camera_head": Intrinsics.from_fov(640, 360, 68.),
                  "camera_chest": Intrinsics.from_fov(424, 240, 78.)},
                 VEGA_TASKS, VEGA_PRIMITIVES, mobile=False)
ROBOTS = {"g1": G1, "vega": VEGA}


def robot_of_task(task_id):
    for spec in ROBOTS.values():
        if task_id in spec.tasks:
            return spec
    raise KeyError(f"unknown task {task_id}")


def select_tasks(robot, selector):
    """Task ids of a robot: one id, a native name, a suite name or 'all'."""
    spec = ROBOTS[robot]
    if selector == "all":
        return list(spec.tasks)
    hits = [t for t, (native, suite) in spec.tasks.items() if selector in (t, native, suite, t.split("/")[1])]
    if not hits:
        raise KeyError(f"no {spec.simulator} task matches {selector}")
    return hits
