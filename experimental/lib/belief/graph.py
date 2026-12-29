"""Persistent object and articulation estimates expressed in one common frame.

Quaternions are scalar-last (xyzw), matching Kinex poses and ROS/tf2.
For a world-fixed graph, predict without a transform. In an ego-fixed graph,
pass the transform from the *previous* frame
to the new one, including the apparent motion of a stationary world point.
"""

from dataclasses import dataclass, field

import numpy as np


def _vector(x, n=3):
    a = np.array(x, dtype=float, copy=True)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"expected {n} finite coordinates")
    return a


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-12:
        raise ValueError("direction or quaternion must be nonzero")
    return v / length


def _covariance(x, *, positive=False):
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        a = np.eye(3) * a
    if a.shape != (3, 3) or not np.isfinite(a).all() or not np.allclose(a.T, a):
        raise ValueError("expected a symmetric 3x3 covariance")
    minimum = np.linalg.eigvalsh(a)[0]
    if minimum < -1e-12 or (positive and minimum <= 0):
        raise ValueError("invalid covariance eigenvalues")
    return a.copy()


def _quat_product(p, q):
    return np.r_[
        p[3] * q[:3] + q[3] * p[:3] + np.cross(p[:3], q[:3]),
        p[3] * q[3] - p[:3] @ q[:3],
    ]


def _rotation_quat(r):
    # The eigenvector form stays conditioned at a half-turn.
    a, b, c = r
    k = np.array(
        [
            [np.trace(r), c[1] - b[2], a[2] - c[0], b[0] - a[1]],
            [c[1] - b[2], a[0] - b[1] - c[2], a[1] + b[0], a[2] + c[0]],
            [a[2] - c[0], a[1] + b[0], b[1] - a[0] - c[2], b[2] + c[1]],
            [b[0] - a[1], a[2] + c[0], b[2] + c[1], c[2] - a[0] - b[1]],
        ]
    )
    w, x, y, z = np.linalg.eigh(k)[1][:, -1]
    q = np.array([x, y, z, w])
    # Eigenvectors have arbitrary sign. At a half-turn choose a positive dominant axis.
    return -q if w < 0 or (w == 0 and q[np.argmax(np.abs(q))] < 0) else q


def _weight(prior, observation):
    if not np.isfinite([prior, observation]).all() or prior < 0 or observation <= 0:
        raise ValueError("observation variance must be positive and prior nonnegative")
    return prior / (prior + observation)


def _fuse_vector(prior, p, measurement, noise):
    r = _covariance(noise, positive=True)
    measurement = _vector(measurement)
    k = np.linalg.solve(p + r, p).T
    residual = np.eye(3) - k
    posterior = residual @ p @ residual.T + k @ r @ k.T
    return prior + k @ (measurement - prior), posterior


@dataclass
class ObjectBelief:
    id: str
    pos_mean: np.ndarray
    pos_cov_3x3: np.ndarray
    orn_quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    mass_mean: float = 1.5
    mass_var: float = 4.0
    friction_mean: float = 0.9
    friction_var: float = 0.25
    articulation_type: str = "unknown"
    hinge_origin: np.ndarray | None = None
    hinge_axis: np.ndarray | None = None
    hinge_stiffness_mean: float = 0.0
    hinge_stiffness_var: float = 1e4
    last_seen_t: float = -np.inf
    contact_confirmed: bool = False
    orientation_var: float = 1.0
    hinge_origin_var: float = 1.0
    hinge_axis_var: float = 1.0

    role: str = "solid_object"
    label: str = ""
    query: str = ""
    affordances: set[str] = field(default_factory=set)
    extent_m: tuple | None = None
    surface_z: float | None = None
    height_m: float | None = None
    table_yaw: float | None = None
    view_count: int = 0
    support_px: int = 0
    depth_modes: int = 1
    occlusion_ratio: float = 0.0
    revision: int = 0
    held_by: str | None = None
    retention_state: str = "free"
    opposed_contact: bool = False
    grip_normal_N: float = 0.0
    finger_closure: float = 0.0
    effector_state: str = "free"
    phase: str = ""
    observed_valid: bool = True

    def __post_init__(self):
        self.pos_mean = _vector(self.pos_mean)
        self.pos_cov_3x3 = _covariance(self.pos_cov_3x3)
        self.orn_quat = _unit(_vector(self.orn_quat, 4))
        if self.hinge_axis is not None:
            self.hinge_axis = _unit(_vector(self.hinge_axis))
        if self.hinge_origin is not None:
            self.hinge_origin = _vector(self.hinge_origin)
        for val in (
            self.mass_var,
            self.friction_var,
            self.hinge_stiffness_var,
            self.hinge_axis_var,
            self.hinge_origin_var,
            self.orientation_var,
        ):
            _weight(val, 1.0)


EntityBelief = ObjectBelief


@dataclass
class BeliefEdge:
    src: str
    rel: str
    dst: str
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DispatchedGoalSnapshot:
    goal_id: str
    skill: str
    target_key: str
    xyz: tuple[float, float, float]
    face: float | None
    belief_revision: int
    stamp_s: float
    horiz_tol_m: float = 0.15
    vert_tol_m: float = 0.05


class BeliefGraph:
    def __init__(self, process_noise=1e-4):
        """process_noise is position covariance growth per second (m²/s)."""
        self.process_noise = _covariance(process_noise)
        self.objects: dict[str, ObjectBelief] = {}
        self.edges: list[BeliefEdge] = []

    def add_edge(self, edge: BeliefEdge):
        self.remove_edges(edge.src, edge.rel, edge.dst)
        self.edges.append(edge)

    def remove_edges(self, src=None, rel=None, dst=None):
        self.edges[:] = [e for e in self.edges if
                         (src is not None and e.src != src) or
                         (rel is not None and e.rel != rel) or
                         (dst is not None and e.dst != dst)]

    def edges_for(self, node_id):
        return [e for e in self.edges if node_id in (e.src, e.dst)]

    def update_robot_embodiment(self, stamp_s: float, *, base_pose=None, camera_pose=None,
                                hands=None, phase: str = "", reach_m: float = .85):
        """Refresh FK nodes and derive directed relations from the current beliefs."""
        if not np.isfinite(stamp_s):
            raise ValueError("invalid FK timestamp")

        def update(key, role, pose):
            node = self.objects.get(key)
            if node is not None and stamp_s < node.last_seen_t:
                return None
            position = _vector(pose["position_m"])
            orientation = _unit(_vector(pose["orientation_xyzw"], 4))
            if node is None:
                node = ObjectBelief(key, position, 1e-4)
                self.add(node)
            node.pos_mean, node.orn_quat = position, orientation
            node.pos_cov_3x3 = np.eye(3) * 1e-4
            node.role, node.phase = role, phase
            node.last_seen_t = float(stamp_s)
            node.observed_valid = True
            node.revision += 1
            if key != "robot/base":
                self.add_edge(BeliefEdge(key, "mounted_on", "robot/base"))
            return node

        if base_pose is not None:
            update("robot/base", "robot_base", base_pose)
        if camera_pose is not None:
            update("robot/camera_head", "robot_sensor", camera_pose)
        for side, pose in (hands or {}).items():
            hand = update(f"robot/hand_{side}", "robot_effector", pose)
            if hand is not None:
                hand.opposed_contact = bool(pose.get("opposed_contact", False))
                hand.grip_normal_N = float(pose.get("grip_normal_N", 0.))
                hand.finger_closure = float(pose.get("finger_closure", 0.))

        base = self.objects.get("robot/base")
        self.remove_edges(src="robot/base", rel="within_reach")
        self.remove_edges(rel="holding")
        slipping = set()
        for obj in self.objects.values():
            if obj.role.startswith("robot_") or obj.id.startswith("robot/"):
                continue
            if obj.held_by in ("right", "left") and obj.retention_state in ("confirmed", "uncertain"):
                key = f"robot/hand_{obj.held_by}"
                self.add_edge(BeliefEdge(key, "holding", obj.id, {"retention_state": obj.retention_state}))
                if obj.retention_state == "uncertain":
                    slipping.add(key)
            if base is not None and obj.observed_valid:
                dist = float(np.linalg.norm(obj.pos_mean[:2] - base.pos_mean[:2]))
                if dist <= reach_m:
                    self.add_edge(BeliefEdge(base.id, "within_reach", obj.id, {"dist_m": round(dist, 4)}))
        for node in self.objects.values():
            if node.role == "robot_effector":
                node.effector_state = "holding" if node.opposed_contact else "free"
                if node.id in slipping:
                    node.effector_state = "slipping"

    def sync_occlusion_edges(self, target_key: str, *, cone_radius_m: float = .20) -> list[str]:
        self.remove_edges(rel="occludes", dst=target_key)
        cam = self.objects.get("robot/camera_head")
        target = self.objects.get(target_key)
        if cam is None or target is None:
            return []
        ray = target.pos_mean - cam.pos_mean
        length = np.linalg.norm(ray)
        if length <= .05:
            return []
        occluders = []
        for hand in self.objects.values():
            if hand.role != "robot_effector" or not hand.id.startswith("robot/hand_"):
                continue
            offset = hand.pos_mean - cam.pos_mean
            t = float(offset @ ray / length ** 2)
            perp = float(np.linalg.norm(offset - t * ray))
            if .05 < t < .98 and perp < cone_radius_m:
                self.add_edge(BeliefEdge(hand.id, "occludes", target_key,
                                         {"perp_dist_m": round(perp, 4), "along_frac": round(t, 3)}))
                occluders.append(hand.id)
        return occluders

    def mark_unobserved(self, key: str, reason: str = "missing"):
        if key in self.objects:
            self[key].observed_valid = False
            self[key].revision += 1
            self.remove_edges(rel="within_reach", dst=key)

    def to_planner_summary(self) -> dict:
        entities = {}
        flags = []
        for key, b in self.objects.items():
            entities[key] = dict(role=b.role, label=b.label, query=b.query, xyz=b.pos_mean.tolist(),
                                 std_xyz=np.sqrt(np.maximum(0, b.pos_cov_3x3.diagonal())).tolist(),
                                 surface_z=b.surface_z, extent_m=b.extent_m, height_m=b.height_m,
                                 table_yaw=b.table_yaw, affordances=sorted(b.affordances),
                                 retention_state=b.retention_state, held_by=b.held_by,
                                 opposed_contact=b.opposed_contact, grip_normal_N=b.grip_normal_N,
                                 finger_closure=b.finger_closure, effector_state=b.effector_state,
                                 phase=b.phase, observed_valid=b.observed_valid, orn_quat=b.orn_quat.tolist(),
                                 occlusion_ratio=b.occlusion_ratio, depth_modes=b.depth_modes,
                                 support_px=b.support_px, view_count=b.view_count, revision=b.revision)
            if b.occlusion_ratio > .25:
                flags.append(f"{key}_occluded")
        relations = [dict(src=e.src, rel=e.rel, dst=e.dst, meta=e.meta.copy()) for e in self.edges]
        return dict(entities=entities, relations=relations, summary_flags=flags)

    def check_preconditions(self, skill: str, target_key: str) -> tuple[bool, list[str]]:
        b = self.objects.get(target_key)
        if b is None:
            return False, ["missing_target"]
        reasons = []
        if not b.observed_valid:
            reasons.append("target_unobserved")
        if b.occlusion_ratio > .25:
            reasons.append("target_occluded")
        if skill == "place":
            payload = self.objects.get("target_object")
            if payload is None or payload.retention_state != "confirmed":
                reasons.append("retention_unconfirmed")
            if b.role != "support_surface" and not b.affordances.intersection({"placeable", "support"}):
                reasons.append("not_placeable")
            if b.surface_z is not None and abs(b.pos_mean[2] - b.surface_z) > .05:
                reasons.append("plane_mismatch")
        elif skill == "pick":
            if b.role != "solid_object" or (b.affordances and "graspable" not in b.affordances):
                reasons.append("not_graspable")
            if b.held_by or b.retention_state != "free":
                reasons.append("not_free")
        return not reasons, reasons

    def validate_active_goal(self, snapshot: DispatchedGoalSnapshot, node: ObjectBelief | None = None) -> dict:
        node = self[snapshot.target_key] if node is None else node
        if node.id != snapshot.target_key:
            raise ValueError("goal and observation refer to different entities")
        delta = node.pos_mean - snapshot.xyz
        horizontal = float(np.linalg.norm(delta[:2]))
        vertical = float(abs(delta[2]))
        invalid = horizontal > snapshot.horiz_tol_m or vertical > snapshot.vert_tol_m
        return dict(invalidated=invalid, horiz_err_m=horizontal, vert_err_m=vertical,
                    total_err_m=float(np.linalg.norm(delta)), reason="target_shift" if invalid else None)

    def add(self, belief: ObjectBelief):
        if belief.id in self.objects:
            raise ValueError(f"duplicate belief {belief.id}")
        self.objects[belief.id] = belief

    def __getitem__(self, id):
        return self.objects[id]

    def predict(self, dt, rotation=None, translation=None):
        """Propagate an unobserved static landmark and its hinge into the new frame."""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1.0)
        ):
            raise ValueError("expected a proper 3D rotation")
        t = np.zeros(3) if translation is None else _vector(translation)
        quat = _rotation_quat(r) if rotation is not None else None
        for b in self.objects.values():
            b.pos_mean = r @ b.pos_mean + t
            b.pos_cov_3x3 = r @ b.pos_cov_3x3 @ r.T + self.process_noise * dt
            if quat is not None:
                b.orn_quat = _unit(_quat_product(quat, b.orn_quat))
            if b.hinge_origin is not None:
                b.hinge_origin = r @ b.hinge_origin + t
            if b.hinge_axis is not None:
                b.hinge_axis = r @ b.hinge_axis

    def observe_visual(
        self,
        id,
        xyz,
        cov,
        t,
        occlusion_fraction=0.0,
        *,
        orn_quat=None,
        orn_var=0.01,
        camera_positions=None,
        target_radius=None,
        capsules=(),
        simultaneous=False,
    ):
        """Fuse vision unless stale or occluded in either contributing view.

        Set simultaneous only for independent cameras exposing at the same timestamp.
        Give camera positions, target radius and current FK capsules to compute
        the gate against the predicted landmark, or pass a precomputed fraction
        (e.g. when the gaze controller already evaluated the same rays).
        """
        b = self[id]
        if not np.isfinite(t) or not 0 <= occlusion_fraction <= 1:
            raise ValueError("invalid timestamp or occlusion fraction")
        if t < b.last_seen_t or (t == b.last_seen_t and not simultaneous) or occlusion_fraction > 0.25:
            return False
        if camera_positions is not None:
            eyes = np.atleast_2d(np.asarray(camera_positions, dtype=float))
            if eyes.shape[1:] != (3,) or not len(eyes) or target_radius is None:
                raise ValueError(
                    "expected one or more camera centres and a target radius"
                )
            capsules = tuple(capsules)
            if any(
                capsule_occlusion(eye, b.pos_mean, target_radius, capsules) > 0.25
                for eye in eyes
            ):
                return False
        if orn_quat is not None:
            q = _unit(_vector(orn_quat, 4))
            gain = _weight(b.orientation_var, orn_var)
            if q @ b.orn_quat < 0:
                q = -q
            angle = np.arccos(np.clip(q @ b.orn_quat, -1.0, 1.0))
            if angle > 1e-8:
                q = _unit(
                    (np.sin((1 - gain) * angle) * b.orn_quat + np.sin(gain * angle) * q)
                    / np.sin(angle)
                )
        b.pos_mean, b.pos_cov_3x3 = _fuse_vector(b.pos_mean, b.pos_cov_3x3, xyz, cov)
        if orn_quat is not None:
            b.orn_quat, b.orientation_var = q, (1 - gain) * b.orientation_var
        b.observed_valid = True
        b.last_seen_t = t
        b.revision += 1
        b.view_count += 1
        return True

    def observe_contact(self, id, object_center_fk, cov):
        """Fuse an object centre inferred from FK, a contact and its grasp offset."""
        b = self[id]
        b.pos_mean, b.pos_cov_3x3 = _fuse_vector(
            b.pos_mean, b.pos_cov_3x3, object_center_fk, cov
        )
        b.contact_confirmed = True

    def release(self, id):
        self[id].contact_confirmed = False

    def observe_parameter(self, id, name, mean, variance):
        """Fuse one independent, identifiable physical measurement and its variance."""
        if (
            name not in {"mass", "friction", "hinge_stiffness"}
            or not np.isfinite(mean)
            or mean < 0
        ):
            raise ValueError("invalid physical measurement")
        b = self[id]
        prior, var = getattr(b, name + "_mean"), getattr(b, name + "_var")
        k = _weight(var, variance)
        setattr(b, name + "_mean", prior + k * (mean - prior))
        setattr(b, name + "_var", (1 - k) * var)

    def observe_hinge(self, id, axis, origin, *, axis_var, origin_var, stiffness=None):
        """Axis-angle variance in rad², origin variance in m², stiffness as (mean, var).

        A line has arbitrary sign and no observable offset along itself.
        Retain the prior's axial coordinate when merging observations.
        """
        b = self[id]
        axis, origin = _unit(_vector(axis)), _vector(origin)
        ka = _weight(b.hinge_axis_var, axis_var)
        ko = _weight(b.hinge_origin_var, origin_var)
        if b.hinge_axis is None:
            new_axis, av = axis, axis_var
        else:
            if axis @ b.hinge_axis < 0:
                axis = -axis
            new_axis = _unit((1 - ka) * b.hinge_axis + ka * axis)
            av = (1 - ka) * b.hinge_axis_var
        if b.hinge_origin is None:
            new_origin, ov = origin, origin_var
        else:
            delta = origin - b.hinge_origin
            new_origin = b.hinge_origin + ko * (delta - (delta @ new_axis) * new_axis)
            ov = (1 - ko) * b.hinge_origin_var
        if stiffness is not None:
            self.observe_parameter(id, "hinge_stiffness", *stiffness)
        b.hinge_axis, b.hinge_axis_var = new_axis, av
        b.hinge_origin, b.hinge_origin_var = new_origin, ov
        b.articulation_type = "revolute"


def stereo_motion_covariance(displacement, innovation, *, deadband=0.04, limit=0.12):
    """Directional uncertainty when consecutive stereo fixes indicate a moving object.

    Lengths are metres. Only motion in the direction of the filter residual
    increases uncertainty. The cap bounds the influence of a single bad stereo fix.
    """
    delta, residual = _vector(displacement), _vector(innovation)
    if not 0 <= deadband < limit or not np.isfinite(limit):
        raise ValueError("motion bounds must be finite with 0 <= deadband < limit")
    distance = np.linalg.norm(delta)
    if distance <= deadband:
        return np.zeros((3, 3))
    direction = delta / distance
    unexplained = min(distance, float(direction @ residual), limit)
    return max(0.0, unexplained - deadband) ** 2 * np.outer(direction, direction)


def capsule_occlusion(camera, target, target_radius, capsules, samples=97):
    """Fraction of uniformly sampled target-disc rays blocked before its near surface.

    Capsules are (a, b, radius) in the camera/target coordinate frame. A zero-length
    spine is a sphere. Overlapping capsules count only once. The cone uses a
    spherical object bound and samples are deterministic.
    """
    camera, target = _vector(camera), _vector(target)
    delta = target - camera
    depth = np.linalg.norm(delta)
    if not np.isfinite(target_radius) or not 0 < target_radius < depth or samples < 1:
        raise ValueError(
            "target must be outside the camera with positive radius and sample count"
        )
    forward = delta / depth
    side = _unit(np.cross(forward, np.eye(3)[np.argmin(abs(forward))]))
    up = np.cross(forward, side)
    i = np.arange(samples)
    radial = np.sqrt((i + 0.5) / samples)
    angle = i * (np.pi * (3 - np.sqrt(5)))
    slope = target_radius / np.sqrt(depth**2 - target_radius**2)
    rays = forward + (radial * slope)[:, None] * (
        np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * up
    )
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    closest = rays @ delta
    stop = closest - np.sqrt(
        np.maximum(0.0, closest**2 - (depth**2 - target_radius**2))
    )
    blocked = np.zeros(samples, dtype=bool)
    for a, b, radius in capsules:
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("invalid capsule radius")
        a, b = _vector(a) - camera, _vector(b) - camera
        spine = b - a
        ss = spine @ spine
        # Minimum distance between finite segments lies on a boundary or
        # at their common perpendicular. Test the four boundary cases first.
        for end in (a, b):
            ray_t = np.clip(rays @ end, 0.0, stop)
            blocked |= np.linalg.norm(rays * ray_t[:, None] - end, axis=1) <= radius
        if ss > 1e-16:
            for end in (np.zeros((1, 3)), rays * stop[:, None]):
                seg_t = np.clip((end - a) @ spine / ss, 0.0, 1.0)
                blocked |= (
                    np.linalg.norm(end - a - seg_t[:, None] * spine, axis=1) <= radius
                )
            rs = rays @ spine
            denom = ss - rs**2
            seg_t = (rs * (rays @ a) - a @ spine) / np.maximum(denom, 1e-16)
            ray_t = rays @ a + rs * seg_t
            valid = (
                (denom > 1e-16)
                & (seg_t >= 0)
                & (seg_t <= 1)
                & (ray_t >= 0)
                & (ray_t <= stop)
            )
            gap = ray_t[:, None] * rays - a - seg_t[:, None] * spine
            blocked |= valid & (np.linalg.norm(gap, axis=1) <= radius)
    return float(blocked.mean())
