"""Deterministic CPU stand-in for g1_newton and vega_wuji: ray-cast RGB-D, kinematic skills, scripted
disturbances. For unit tests and dry runs of the executive. It is not a physics simulator.

The renderer casts one ray per pixel against boxes, vertical cylinders and
the floor, shades the palette albedo and applies the same AgX display
transform as the kinex-sim sensor streams, so the offline grounder sees the
hues it is calibrated for. Depth is the distance to the image plane.

The world's true poses are read only by the robot model (as a simulator
does) and by SyntheticJudge, which is SIMULATION-ONLY: an offline evaluator
whose records carry sim_only = true and never reach the executive.

Robot state replies follow the kinex-sim contracts: g1 (pelvis odometry,
optical camera poses, Inspire normal-force zones, phase, generation, stopped)
and vega (54 joints, 2 x 16 normal forces, cameras, phase, generation).
"""
from dataclasses import dataclass, field

import numpy as np

from grounding import PALETTE, agx_display, srgb_to_linear
from robots import G1, VEGA
from sensors import Intrinsics, RGBDFrame, look_optical, matrix_to_quat
from hardware import TACTILE_ZONES

GREY = {"wall": (.72, .72, .70), "floor": (.45, .44, .42), "table": (.55, .45, .35),
        "obstacle": (.50, .50, .52), "person": (.62, .55, .50), "desk": (.60, .52, .42)}
LIGHT = np.array([.35, .25, .9]) / np.linalg.norm([.35, .25, .9])


@dataclass
class Box:
    name: str
    centre: np.ndarray
    half: np.ndarray
    colour: tuple
    kind: str = "static"
    yaw: float = 0.

    def __post_init__(self):
        self.centre, self.half = np.asarray(self.centre, float), np.asarray(self.half, float)


@dataclass
class Cylinder:
    name: str
    xy: np.ndarray
    z0: float
    z1: float
    radius: float
    colour: tuple
    kind: str = "static"

    def __post_init__(self):
        self.xy = np.asarray(self.xy, float)


def _hit_box(eye, dirs, b):
    c, s = np.cos(-b.yaw), np.sin(-b.yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    o = R @ (eye - b.centre)
    d = dirs @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1. / np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0, t1 = (-b.half - o) * inv, (b.half - o) * inv
    tmin, tmax = np.minimum(t0, t1), np.maximum(t0, t1)
    near, far = tmin.max(1), tmax.min(1)
    hit = (near <= far) & (far > 0)
    t = np.where(near > 1e-6, near, np.inf)
    axis = np.argmax(tmin, 1)
    normal_local = np.zeros_like(d)
    normal_local[np.arange(len(d)), axis] = -np.sign(d[np.arange(len(d)), axis])
    return np.where(hit, t, np.inf), normal_local @ R


def _hit_cylinder(eye, dirs, c):
    o = eye[:2] - c.xy
    d = dirs[:, :2]
    a = (d * d).sum(1)
    b = 2 * (d @ o)
    cc = o @ o - c.radius ** 2
    disc = b * b - 4 * a * cc
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, 1e-12))
    z = eye[2] + t * dirs[:, 2]
    side = (disc >= 0) & (t > 1e-6) & (z >= c.z0) & (z <= c.z1)
    t_side = np.where(side, t, np.inf)
    n_side = np.zeros_like(dirs)
    p = eye[:2] + t[:, None] * d
    n_side[:, :2] = (p - c.xy) / c.radius
    with np.errstate(divide="ignore", invalid="ignore"):
        t_cap = (c.z1 - eye[2]) / dirs[:, 2]
    pc = eye[:2] + t_cap[:, None] * d
    cap = (t_cap > 1e-6) & (np.linalg.norm(pc - c.xy, axis=1) <= c.radius) & (eye[2] > c.z1)
    t_cap = np.where(cap, t_cap, np.inf)
    use_cap = t_cap < t_side
    normal = np.where(use_cap[:, None], np.array([0., 0., 1.]), n_side)
    return np.minimum(t_side, t_cap), normal


def render(prims, K, T_world_cam, exposure=2., noise=None):
    """(rgb uint8, depth float32) of the primitives and the floor seen by an optical camera."""
    rays = K.rays().reshape(-1, 3)
    R, eye = T_world_cam[:3, :3], T_world_cam[:3, 3]
    dirs = rays @ R.T                       # z_cam = 1, so the ray parameter is the depth
    best = np.full(len(dirs), np.inf)
    colour = np.zeros((len(dirs), 3))
    normal = np.zeros((len(dirs), 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(dirs[:, 2] < -1e-9, -eye[2] / dirs[:, 2], np.inf)
    best[:] = t_floor
    colour[:] = srgb_to_linear(GREY["floor"])
    normal[:] = [0, 0, 1]
    for p in prims:
        t, n = _hit_box(eye, dirs, p) if isinstance(p, Box) else _hit_cylinder(eye, dirs, p)
        closer = t < best
        best[closer] = t[closer]
        colour[closer] = srgb_to_linear(p.colour)
        normal[closer] = n[closer]
    shade = .55 + .45 * np.abs(normal @ LIGHT)
    lit = colour * shade[:, None] * exposure
    lit[~np.isfinite(best)] = 0.
    h, w = K.height, K.width
    rgb = agx_display(lit.reshape(h, w, 3))
    depth = np.where(np.isfinite(best), best, 0.).astype(np.float32).reshape(h, w)
    if noise is not None:
        depth *= noise.normal(1., .003, depth.shape).astype(np.float32)
    return rgb, depth


# ------------------------------------------------------------------ worlds
@dataclass
class World:
    task: str
    robot: str
    seed: int
    prims: list
    start: tuple                              # base x, y, yaw
    instruction: str
    target_colour: str = "red"
    target_name: str = "target_object"
    mat_name: str = "target_mat"
    events: dict = field(default_factory=dict)   # scripted disturbances
    delegated_s: float = 0.

    def prim(self, name):
        return next(p for p in self.prims if p.name == name)


def _room(L=9., W=7., H=2.4):
    t = .1
    return [Box("wall_s", [L / 2, -t / 2, H / 2], [L / 2, t / 2, H / 2], GREY["wall"], "wall"),
            Box("wall_n", [L / 2, W + t / 2, H / 2], [L / 2, t / 2, H / 2], GREY["wall"], "wall"),
            Box("wall_w", [-t / 2, W / 2, H / 2], [t / 2, W / 2, H / 2], GREY["wall"], "wall"),
            Box("wall_e", [L + t / 2, W / 2, H / 2], [t / 2, W / 2, H / 2], GREY["wall"], "wall")]


def _table(name, xy, half=(.4, .3), z=.75):
    return Box(name, [xy[0], xy[1], z / 2], [half[0], half[1], z / 2], GREY["table"], "table")


def g1_world(native, seed):
    rng = np.random.default_rng(seed)
    colour = ["red", "orange", "blue", "purple", "green", "yellow"][seed % 6]
    j = lambda s=.15: rng.uniform(-s, s)   # noqa: E731
    prims = _room()
    start = (1.2, 3.5 + j(), j(.2))
    src = np.array([3.0 + j(), 3.5 + j(.3)])
    dst = np.array([6.8 + j(), 3.5 + j(.6)])
    events = {}
    if native == "pick_place_local":
        src, dst = np.array([2.3, 3.2 + j(.1)]), np.array([2.3, 4.1 + j(.1)])
    if native == "visnav_search_and_fetch":
        start = (4.5, 3.5, np.pi)        # facing away from the object table
        src = np.array([6.5 + j(), 5.4 + j(.2)])
        dst = np.array([2.0 + j(), 1.6 + j(.2)])
    prims.append(_table("table_src", src))
    mat_table_half = (.8, .35) if native == "async_moving_target" else (.45, .35)
    if native == "pick_place_local":
        mat_table_half = (.4, .25)
    prims.append(_table("table_dst", dst, mat_table_half))
    top = .75
    if native == "locomanip_shelf_height":
        prims[-2] = _table("table_src", src, z=1.0)
        top = 1.0
    shape_h = .12
    prims.append(Box("target_object", [src[0], src[1], top + shape_h / 2], [.03, .03, shape_h / 2],
                     PALETTE[colour], "object"))
    mat_xy = dst - ([.35, 0] if native == "async_moving_target" else [0, 0])
    prims.append(Box("target_mat", [mat_xy[0], mat_xy[1], .755], [.15, .15, .005], PALETTE["teal"], "mat"))
    if native == "locomanip_clutter_pick":
        for k in range(3):
            other = ["green", "blue", "yellow", "purple"][(seed + k + 1) % 4]
            if other == colour:
                other = "orange"
            prims.append(Box(f"clutter_{k}", [src[0] - .2 + .2 * k, src[1] + .2, top + .04], [.025, .025, .04],
                             PALETTE[other], "object"))
    if native == "visnav_obstacle_slalom":
        for k, x in enumerate((4.2, 5.4)):
            y = 3.5 + (.55 if k % 2 == 0 else -.55) + j(.1)
            prims.append(Box(f"obstacle_{k}", [x, y, .5], [.25, .3, .5], GREY["obstacle"], "obstacle"))
    if native == "visnav_doorway_fetch":
        door_y, half = 3.5 + j(.3), .5
        prims.append(Box("partition_a", [4.9, door_y - half - 1.75, 1.2], [.05, 1.75, 1.2], GREY["wall"], "wall"))
        prims.append(Box("partition_b", [4.9, door_y + half + 1.75, 1.2], [.05, 1.75, 1.2], GREY["wall"], "wall"))
    if native == "async_moving_target":
        events["pad_shift"] = {"trigger": "place_started", "delay_s": .3, "shift": [.6, 0., 0.], "duration_s": .8}
    if native == "async_dynamic_obstacle":
        events["pedestrian"] = {"trigger": "carry_walk", "distance_m": 3.2, "speed_m_s": .7, "dwell_s": 3.5}
        prims.append(Cylinder("person", [-5., -5.], 0., 1.7, .22, GREY["person"], "person"))
    delegated = native in ("locomanip_bimanual_box", "locomanip_bimanual_inspire", "push_button_then_fetch",
                           "drawer_open_pick", "locomanip_multi_table")
    if native == "push_button_then_fetch":
        prims.append(Box("button", [src[0] + .3, src[1] - .2, top + .02], [.03, .03, .02], PALETTE["magenta"],
                         "marker"))
    if native == "drawer_open_pick":
        prims.append(Box("handle", [src[0] - .41, src[1], .55], [.01, .06, .015], PALETTE["lime"], "marker"))
    return World(native, "g1", seed, prims, start, f"Put the {colour} block on the teal mat.", colour,
                 events=events, delegated_s=9. if delegated else 0.)


DESK_Z = .71096
DESK_XY = ((-.123, .591), (-.889, .364))


def vega_world(native, seed):
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = DESK_XY
    prims = [Box("desk", [(x0 + x1) / 2, (y0 + y1) / 2, DESK_Z / 2], [(x1 - x0) / 2, (y1 - y0) / 2, DESK_Z / 2],
                 GREY["desk"], "table")]
    j = lambda s=.025: rng.uniform(-s, s)   # noqa: E731
    xy = np.array([.25 + j(), -.25 + j()])
    if native == "press_button":
        prims.append(Box("button", [xy[0], xy[1], DESK_Z + .015], [.025, .025, .015], PALETTE["magenta"], "marker"))
        target, colour = "button", "magenta"
    else:
        prims.append(Box("target_object", [xy[0], xy[1], DESK_Z + .05], [.03, .03, .05], PALETTE["orange"], "object"))
        target, colour = "target_object", "orange"
    if native in ("place_inside", "bimanual_rearrange"):
        prims.append(Box("container", [xy[0] + .05, xy[1] + .3, DESK_Z + .03], [.08, .08, .03], PALETTE["blue"],
                         "object"))
    return World(native, "vega", seed, prims, (0., 0., 0.), f"vega {native}", colour, target_name=target,
                 delegated_s=0. if native == "press_button" else 7.)


# ------------------------------------------------------------------ robot models
PERIOD = .02


class SyntheticRobot:
    """The kinematic robot and its world. step() advances one 50 Hz tick. Programs are generators that
    yield once per tick and return a result dict."""

    def __init__(self, world, camera_scale=.25, noise_seed=None):
        self.world, self.robot = world, world.robot
        self.spec = G1 if self.robot == "g1" else VEGA
        self.t, self.steps = 0., 0
        self.generation, self.stopped, self.phase = 0, False, "idle"
        self.program, self.goal, self.result = None, None, None
        self.held, self.grip = None, 0.
        self.contact_peaks = {"wall": 0., "table": 0., "obstacle": 0., "person": 0.}
        self.event_log = {}
        self.placed_xy = None
        self.pressed = False
        self.squeezes = 0
        self.slip = None
        self.noise = None if noise_seed is None else np.random.default_rng(noise_seed)
        base = self.spec.cameras["camera_head"]
        w, h = int(base.width * camera_scale), int(base.height * camera_scale)
        fovy = 68.
        self.K = Intrinsics.from_fov(w, h, fovy, base.pixel_offset)
        self.base = np.array(world.start, float)
        self.hands = {"left": np.array([.75, .25, 1.0]), "right": np.array([.75, -.25, 1.0])}
        self.tactile_vega = np.zeros((2, 16))
        self._pending = {}

    # ---------------------------------------------------- sensing (onboard)
    def camera_pose(self, camera="camera_head"):
        if self.robot == "g1":
            x, y, yaw = self.base
            eye = np.array([x + .1 * np.cos(yaw), y + .1 * np.sin(yaw), 1.25])
            pitch = np.radians(22.)
            fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
            return look_optical(eye, eye + fwd)
        eye = np.array([.95, -.25, 1.45])
        pitch = np.radians(42.)
        fwd = np.array([-np.cos(pitch), 0., -np.sin(pitch)])
        return look_optical(eye, eye + fwd)

    def frame(self, camera="camera_head", seq=0):
        T = self.camera_pose(camera)
        rgb, depth = render(self.visible_prims(), self.K, T, noise=self.noise)
        return RGBDFrame(camera, self.t, rgb, depth, self.K, T, self.tactile_N(), self.base.copy(), seq)

    def visible_prims(self):
        prims = list(self.world.prims)
        if self.robot == "g1" and self.held is not None:
            # The stowed object is beside the hip, below the head camera's view.
            prims = [p for p in prims if p.name != self.held]
        return prims

    def tactile_packet(self, side="right"):
        holding = side == "right" and self.held is not None
        zones = {}
        for z in TACTILE_ZONES:
            force = 0.
            if holding:
                force = {"thumb": 4., "index": 2.5, "middle": 2.5, "palm": 1.}.get(z, 0.) * self.grip
            zones[z] = {"normal_N": force, "cop_wrist_m": [.2, .06, 0.] if force > 0 else None, "active": force > .3}
        x, y, yaw = self.base
        wrist = [x + .3 * np.cos(yaw), y + .3 * np.sin(yaw), .9]
        q = matrix_to_quat(np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]))
        digits = {d: {"q_rad": 1. if holding else 0., "target_rad": 1.4 if holding else 0.,
                      "stall_error_rad": .4 if holding else 0., "status": "stalled_contact" if holding else "open"}
                  for d in ("pinky", "ring", "middle", "index", "thumb_pitch", "thumb_yaw")}
        return {"time_s": round(self.t, 4), "frame": f"{side}_wrist_yaw_link", "side": side,
                "wrist_pose": {"position_m": wrist, "orientation_xyzw": q.tolist()}, "zones": zones,
                "digits": digits, "opposed_contact": bool(holding and self.grip > .3)}

    def tactile_N(self):
        if self.robot == "g1":
            p = self.tactile_packet()
            return np.array([p["zones"][z]["normal_N"] for z in TACTILE_ZONES])
        return self.tactile_vega.ravel().copy()

    def robot_state(self):
        T = self.camera_pose()
        cams = {"camera_head": {"position_m": T[:3, 3].tolist(), "orientation_xyzw": matrix_to_quat(T[:3, :3]).tolist()}}
        common = {"time_s": round(self.t, 4), "phase": self.phase, "generation": self.generation,
                  "stopped": self.stopped, "cameras": cams}
        if self.robot == "g1":
            x, y, yaw = self.base
            q = [0., 0., np.sin(yaw / 2), np.cos(yaw / 2)]
            return {**common, "pelvis": {"position_m": [x, y, .79], "orientation_xyzw": q},
                    "joints": [f"joint_{i}" for i in range(29)], "position_rad": [0.] * 29,
                    "velocity_rad_s": [0.] * 29, "tactile": self.tactile_packet()}
        return {**common, "joints": [f"joint_{i}" for i in range(54)], "position_rad": [0.] * 54,
                "velocity_rad_s": [0.] * 54, "targets_rad": [0.] * 54,
                "tactile": {"channels": [f"link_{i}" for i in range(32)], "shape": [2, 16], "unit": "N",
                            "quantity": "normal force per hand link, any surface",
                            "normal_N": self.tactile_vega.tolist()}}

    # ---------------------------------------------------- execution
    def start(self, goal):
        if self.program is not None:
            self.end("replaced")
        self.goal, self.result, self.stopped = dict(goal), None, False
        skill = goal.get("skill")
        native = self.world.task
        if skill == native:
            self.program = self._delegated(goal)
        elif skill in self.spec.primitives:
            self.program = getattr(self, f"_{self.robot}_{skill}")(**{k: v for k, v in goal.items()
                                                                       if k not in ("skill", "finish")})
        else:
            self.result = {"status": "aborted", "success": False,
                           "message": f"expected skill {native} or one of {list(self.spec.primitives)}"}
            return
        self.phase = skill

    def end(self, reason):
        """/<robot>/stop: end the program at this tick and hold."""
        if self.program is None:
            self.stopped = True
            return False
        self.program.close()
        self.program = None
        self.generation += 1
        self.stopped = True
        self.phase = "stand hold" if self.robot == "g1" else "stopped hold"
        self.result = {"status": "aborted", "success": False, "message": reason, "generation": self.generation}
        return True

    def squeeze(self):
        """Fast-path slip arrest: re-close the grip (the hand's own reflex command)."""
        if self.held is not None:
            self.grip = 1.
            self.squeezes += 1
            self.slip = None

    def step(self):
        if self.program is not None:
            try:
                next(self.program)
            except StopIteration as done:
                out = done.value or {"success": True}
                self.result = {"status": "succeeded" if out.get("success") else "aborted", **out}
                self.program = None
                self.phase = "idle"
        self._disturbances()
        self.t = round(self.t + PERIOD, 6)
        self.steps += 1

    # ---------------------------------------------------- scripted disturbances
    def _disturbances(self):
        ev = self.world.events
        if "pad_shift" in ev and "pad_shift" not in self.event_log:
            e = ev["pad_shift"]
            if self.phase == "place" and "place_t0" in self._pending and self.t >= self._pending["place_t0"] + e["delay_s"]:
                self.event_log["pad_shift"] = {"t0": self.t, **e}
                mat = self.world.prim(self.world.mat_name)
                self._pending["pad"] = (self.t, mat.centre.copy(), np.asarray(e["shift"], float), e["duration_s"])
        if "pad" in self._pending:
            t0, c0, shift, dur = self._pending["pad"]
            mat = self.world.prim(self.world.mat_name)
            mat.centre = c0 + shift * min(1., (self.t - t0) / dur)
        if "pedestrian" in ev:
            self._pedestrian(ev["pedestrian"])
        if self.slip is not None and self.held is not None:
            t0, rate = self.slip
            if self.t >= t0:
                self.grip = max(0., self.grip - rate * PERIOD)
                if self.grip < .25:
                    self.event_log.setdefault("drop", {"t0": self.t})
                    obj = self.world.prim(self.held)
                    x, y, _ = self.base
                    obj.centre = np.array([x + .3, y, obj.half[2]])
                    self.held, self.grip, self.slip = None, 0., None

    def inject_slip(self, delay_s=.5, rate_per_s=4.):
        self.slip = (self.t + delay_s, rate_per_s)

    def _pedestrian(self, e):
        person = self.world.prim("person")
        log = self.event_log.get("pedestrian")
        if log is None:
            mat = self.world.prim(self.world.mat_name).centre
            goal = self._pending.get("walk_goal")
            if self.held is not None and self.phase == "walk_to" and goal is not None and \
                    np.linalg.norm(goal - self.base[:2]) > 1.6 and \
                    np.linalg.norm(mat[:2] - self.base[:2]) < e["distance_m"] + 1.2:
                fwd = (goal - self.base[:2]) / np.linalg.norm(goal - self.base[:2])
                side = np.array([-fwd[1], fwd[0]])
                cross = self.base[:2] + fwd * 1.5
                self.event_log["pedestrian"] = log = {"t0": self.t, "start": (cross + side * 1.6).tolist(),
                                                      "cross": cross.tolist(), "end": (cross - side * 1.8).tolist(),
                                                      **e}
            else:
                return
        start, cross, end = (np.asarray(log[k]) for k in ("start", "cross", "end"))
        t = self.t - log["t0"]
        t1 = np.linalg.norm(cross - start) / e["speed_m_s"]
        if t < t1:
            p = start + (cross - start) * t / t1
        elif t < t1 + e["dwell_s"]:
            p = cross
        else:
            t2 = np.linalg.norm(end - cross) / e["speed_m_s"]
            p = cross + (end - cross) * min(1., (t - t1 - e["dwell_s"]) / t2)
        person.xy = p

    # ---------------------------------------------------- g1 primitives
    def _blocked(self, xy, radius=.25):
        """Penetration depth (m) and kind of the deepest obstacle the base disc at xy overlaps."""
        worst, kind = 0., None
        for p in self.world.prims:
            if p.kind not in ("wall", "table", "obstacle", "person"):
                continue
            if isinstance(p, Cylinder):
                pen = radius + p.radius - np.linalg.norm(xy - p.xy)
            else:
                c, s = np.cos(-p.yaw), np.sin(-p.yaw)
                local = np.array([[c, -s], [s, c]]) @ (xy - p.centre[:2])
                q = np.abs(local) - p.half[:2]
                outside = np.linalg.norm(np.maximum(q, 0))
                pen = radius - outside if outside > 0 else radius + min(-q.max(), radius)
            if pen > worst:
                worst, kind = pen, p.kind
        return worst, kind

    def _turn(self, yaw, rate=1.2):
        while True:
            err = np.angle(np.exp(1j * (yaw - self.base[2])))
            if abs(err) < .02:
                return
            self.base[2] += np.clip(err, -rate * PERIOD, rate * PERIOD)
            yield

    def _g1_walk_to(self, xy, face=None, speed=.5):
        goal = np.asarray(xy, float)[:2]
        self._pending["walk_goal"] = goal
        yield from self._turn(float(np.arctan2(*(goal - self.base[:2])[::-1])))
        limit = self.t + 3 * np.linalg.norm(goal - self.base[:2]) / speed + 6.
        while np.linalg.norm(goal - self.base[:2]) > .05:
            if self.t > limit:
                return {"success": False, "message": "walk blocked", "pose": self.base.tolist()}
            step = goal - self.base[:2]
            step = step / np.linalg.norm(step) * min(speed * PERIOD, np.linalg.norm(step))
            nxt = self.base[:2] + step
            pen, kind = self._blocked(nxt)
            if pen > 0:
                self.contact_peaks[kind] = max(self.contact_peaks[kind], 1500. * min(pen, .1))
                if pen > .05:          # pushing against something it cannot move
                    yield
                    continue
            self.base[:2] = nxt
            self.base[2] = float(np.arctan2(step[1], step[0]))
            yield
        if face is not None:
            yield from self._turn(float(face))
        return {"success": True, "pose": self.base.tolist()}

    def _g1_turn_to(self, yaw):
        yield from self._turn(float(yaw))
        return {"success": True, "pose": self.base.tolist()}

    def _g1_stand(self, seconds=1.):
        for _ in range(int(seconds / PERIOD)):
            yield
        return {"success": True}

    def _g1_look(self, colour, shape=None):
        yield
        return {"success": True, "objects": [], "mat": None}

    def _wait(self, seconds):
        for _ in range(int(round(seconds / PERIOD))):
            yield

    def _g1_pick(self, xyz, face=None, surface_z=None, object_yaw=None):
        xyz = np.asarray(xyz, float)
        if face is not None:
            yield from self._turn(float(face))
        if np.linalg.norm(xyz[:2] - self.base[:2]) > .9:
            return {"success": False, "message": "out of reach"}
        yield from self._wait(2.0)
        obj = self.world.prim(self.world.target_name)
        if np.linalg.norm(obj.centre - xyz) > .06:
            yield from self._wait(.5)
            return {"success": False, "message": "GRASP_INSUFFICIENT_CONTACTS"}
        self.held, self.grip = obj.name, 1.
        yield from self._wait(.5)
        return {"success": True, "message": "GRASP_CONFIRMED"}

    def _support_top(self, xy):
        top = 0.
        for p in self.world.prims:
            if isinstance(p, Box) and p.name != self.held and p.kind in ("table", "mat"):
                if np.all(np.abs(xy - p.centre[:2]) <= p.half[:2]):
                    top = max(top, p.centre[2] + p.half[2])
        return top

    def _g1_place(self, xyz, face=None):
        xyz = np.asarray(xyz, float)
        if self.held is None:
            return {"success": False, "message": "nothing held"}
        if face is not None:
            yield from self._turn(float(face))
        if np.linalg.norm(xyz[:2] - self.base[:2]) > .95:
            return {"success": False, "message": "out of reach"}
        self._pending["place_t0"] = self.t
        yield from self._wait(2.2)               # reach out and lower; the release is at the end
        obj = self.world.prim(self.held)
        obj.centre = np.array([xyz[0], xyz[1], self._support_top(xyz[:2]) + obj.half[2]])
        self.placed_xy = xyz[:2].copy()
        self.held, self.grip = None, 0.
        yield from self._wait(.6)
        return {"success": True, "placed_xyz": obj.centre.tolist()}

    def _delegated(self, goal):
        for _ in range(int(self.world.delegated_s / PERIOD)):
            yield
        self.event_log["delegated_done"] = {"t0": self.t}
        return {"success": True, "message": "synthetic task program"}

    # ---------------------------------------------------- vega primitives
    def _vega_look(self):
        yield
        return {"success": True, "clusters": []}

    def _vega_home(self, seconds=2.):
        targets = {"left": np.array([.75, .25, 1.0]), "right": np.array([.75, -.25, 1.0])}
        yield from self._move_hands(targets, seconds)
        return {"success": True}

    def _move_hands(self, targets, seconds):
        start = {s: self.hands[s].copy() for s in targets}
        n = max(1, int(seconds / PERIOD))
        for k in range(1, n + 1):
            for s, goal in targets.items():
                self.hands[s] = start[s] + (np.asarray(goal, float) - start[s]) * k / n
            yield

    def _vega_reach_pose(self, side, xyz, xyzw, seconds=1.5):
        yield from self._move_hands({side: np.asarray(xyz, float)}, seconds)
        return {"success": True, "ok": True}

    def _vega_pre_grasp(self, side, shape, seconds=.5):
        yield from self._wait(seconds)
        return {"success": True}

    def _vega_tactile_close(self, sides=("right",)):
        yield from self._wait(.6)
        obj = self.world.prim(self.world.target_name)
        done = {s: bool(np.linalg.norm(self.hands[s] - obj.centre) < .05) for s in sides}
        for s, ok in done.items():
            self.tactile_vega[0 if s == "left" else 1, :5] = 2. if ok else 0.
        return {"success": all(done.values()), "contact": done}

    def _vega_press_until_click(self, side, direction=(0, 0, -1), click_N=2.5, max_travel=.04):
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        button = self.world.prim("button") if self.world.target_name == "button" else None
        row = 0 if side == "left" else 1
        travel = 0.
        while travel < max_travel:
            self.hands[side] = self.hands[side] + d * .002
            travel += .002
            tip = self.hands[side]
            if button is not None and np.all(np.abs(tip[:2] - button.centre[:2]) <= button.half[:2]) \
                    and tip[2] <= button.centre[2] + button.half[2]:
                force = 400. * (button.centre[2] + button.half[2] - tip[2]) + 1.
                self.tactile_vega[row, 1] = force
                if force >= click_N:
                    self.pressed = True
                    self.event_log.setdefault("click", {"t0": self.t})
                    yield
                    self.tactile_vega[row, 1] = 0.
                    return {"success": True, "clicked": True, "travel_m": travel}
            elif tip[2] <= DESK_Z:
                self.tactile_vega[row, 1] = 30.
                yield
                self.tactile_vega[row, 1] = 0.
                return {"success": False, "clicked": False, "travel_m": travel, "message": "desk contact"}
            yield
        return {"success": False, "clicked": False, "travel_m": travel}

    def _vega_hold(self, seconds=1.):
        yield from self._wait(seconds)
        return {"success": True}


class SyntheticJudge:
    """SIMULATION-ONLY offline evaluator: reads true poses. Never passed to the executive."""

    def __init__(self, robot):
        self.robot = robot

    def measures(self):
        r, w = self.robot, self.robot.world
        out = {"sim_only": True, "task": w.task, "seed": w.seed, "events": dict(r.event_log),
               "peak_contact_N": {k: round(v, 2) for k, v in r.contact_peaks.items()}}
        if w.delegated_s:
            out["passed"] = "delegated_done" in r.event_log
            return out
        if w.robot == "vega":
            out["passed"] = bool(r.pressed)
            return out
        obj, mat = w.prim(w.target_name), w.prim(w.mat_name)
        error = float(np.linalg.norm(obj.centre[:2] - mat.centre[:2]))
        on_mat = bool(np.all(np.abs(obj.centre[:2] - mat.centre[:2]) <= mat.half[:2]))
        resting = r.held is None and obj.centre[2] > mat.centre[2]
        out.update(target_error_m=error, placed_on_target=bool(on_mat and resting), dropped="drop" in r.event_log)
        out["passed"] = bool(on_mat and resting)
        return out


def make_world(task_id, seed):
    native = (G1.tasks.get(task_id) or VEGA.tasks[task_id])[0]
    return (g1_world if task_id.startswith("g1_newton/") else vega_world)(native, seed)
