"""Shared dual-robot executive: one controller for g1_newton (14 tasks) and vega_wuji (7 desk tasks).

Modes (the A/B ablation):

  sync           sense -> ground -> act, one step at a time. An action runs to
                 its end before the next frame is grounded; corridor and slip
                 checks run only between actions. This is the baseline.
  kinex-async  the watcher, the change-gated grounding worker and the 50 Hz
                 reflex run beside execution. A hazard in the corridor, a
                 target that moved or a slip barges in: generation++, then
                 /<robot>/stop, then a re-plan from a fresh frame.

Both modes keep the post-action fresh-frame invariant: after every action or
preemption the next decision waits for a frame with stamp > action end.

Plans. Fetch-and-place tasks (pick-place-local, room transfer, shelf height,
clutter, visnav-*, async-*) run on this executive's own perception: offline
or VLM grounding, the visnav map and the robot's primitives. Tasks whose
motions the primitives cannot express (button press, drawer, bimanual, multi
table on g1; the dexterous desk tasks but press-button on vega) delegate the
motion to the simulator's task program and supervise it (stop on contact or
slip, retry once). Every input is onboard; the judge is read only after the
episode, for the summary.
"""
import asyncio
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from camera_stream import (AsyncVisualTactileWatcher, ChangeGate, ContactArrest, GateConfig, GenerationFence, Hazard,
                           ReflexLoop, SlipArrest, preempt, wait_first)
from grounding import SURFACE_VARIANCE_FLOOR, facing, localize, observe, table_yaw_at, upright_geometry
from hardware import assert_hardware_ready
from kinex_lib import BeliefEdge, BeliefGraph, DispatchedGoalSnapshot, ObjectBelief
from planner import GraphPlanner, parse_fetch_place_goal
from visnav import OccupancyMap, YieldPolicy, corridor_blocked, waypoint_beliefs

PRIMITIVE_PLANS = {"pick_place_local", "locomanip_room_transfer", "locomanip_shelf_height", "locomanip_clutter_pick",
                   "visnav_obstacle_slalom", "visnav_search_and_fetch", "visnav_doorway_fetch",
                   "async_moving_target", "async_dynamic_obstacle", "press_button"}
REACH_ZONES = ((-.10, .15, -.20, -.025), (.03, .15, -.06, .06))
MODES = ("sync", "kinex-async")


@dataclass
class ExecConfig:
    mode: str = "kinex-async"
    stance_m: float = .6
    reach_m: float = .85              # the place/pick reach the primitives accept, with margin
    leg_m: float = 2.2
    max_legs: int = 14
    max_looks: int = 7
    stop_ahead_m: float = 1.3
    carry_exclude_m: float = .75          # corridor start while holding (own hand and object)
    reroute_after_s: float = 2.5
    shift_tol_m: float = .15
    max_replace: int = 3
    episode_timeout_s: float = 300.
    fresh_timeout_s: float = 5.
    search_offset_rad: float | None = None     # habit parameter: where the target was found last time
    gate: GateConfig = field(default_factory=GateConfig)


class Episode:
    """Bookkeeping that ends up in the JSON summary."""

    def __init__(self):
        self.events, self.belief_trace, self.interrupts, self.fresh = [], [], [], []
        self.stages, self.actions, self.plan_trace = [], [], []
        self.grounder_calls = self.decisions = self.slip_arrests = 0
        self.fenced = 0
        self.found_offset = None


class Executive:
    def __init__(self, backend, grounder, config=None, keyframes=None, video=None):
        if (config or ExecConfig()).mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.b, self.grounder = backend, grounder
        self.c = config or ExecConfig()
        self.spec, self.clock = backend.spec, backend.clock
        self.keyframes = keyframes
        self.video = video
        self.async_mode = self.c.mode == "kinex-async"
        self.graph = BeliefGraph(process_noise=1e-4)
        self.fence = GenerationFence()
        self.ep = Episode()
        self.map = None
        self.inflight = None                # (generation, goal, static occupancy snapshot)
        self.active_goal: DispatchedGoalSnapshot | None = None
        self._latest_capture = {}
        self.full_view_pixels = {}          # peak accepted support per key
        self._last_vlm_vis = None
        self._last_truncated = {}
        self._centered_marks = set()
        self._rejected_count = 0
        self.geometry = {}                  # key -> upright_geometry of its last grounding
        self.grasp_keys = set()             # keys grounded as grasp points (upright_geometry)
        self.last_action_end = -np.inf
        self.watch_query = None             # (key, query) the grounding worker tracks
        self.policy = YieldPolicy(self.c.stop_ahead_m, self.c.reroute_after_s)
        self.watcher = AsyncVisualTactileWatcher(self.b.capture, self.clock, ChangeGate(self.c.gate),
                                                 detectors=[self._corridor_detector], on_hazard=self._on_hazard,
                                                 on_frame=self._record_frame)
        self.reflex = ReflexLoop(self.b.read_state, self.clock, self.fence, 50.,
                                 guards=[SlipArrest(), ContactArrest()], on_hazard=self._on_reflex)
        self._tasks = []
        self._lock = asyncio.Lock()

    def _record_frame(self, frame):
        if self.video is None:
            return
        g_label = f"{self.grounder.model} ({self.grounder.reasoning_effort})" \
            if hasattr(self.grounder, "model") else "offline"
        phase = self.inflight[1].get("skill", "idle") if self.inflight is not None else "idle"
        peak_n = float(np.max(frame.tactile_N, initial=0.0)) if getattr(frame, "tactile_N", None) is not None else 0.0
        hud_state = {
            "stamp_s": float(frame.stamp_s),
            "generation": self.fence.generation,
            "phase": phase,
            "peak_n": peak_n,
            "grounder_label": g_label,
            "calls": self.ep.grounder_calls,
            "interrupts": len(self.ep.interrupts),
            "rejected": self._rejected_count,
            "beliefs": {k: n.pos_mean.tolist() for k, n in self.graph.objects.items()},
            "vlm_vis": self._last_vlm_vis,
        }
        self.video.record(frame, hud_state)

    def _update_map(self, frame):
        holding = any(n.contact_confirmed for n in self.graph.objects.values())
        return self.map.update(frame, self_exclude_m=self.c.carry_exclude_m if holding else None)

    # ------------------------------------------------------------ logging
    def log(self, kind, **detail):
        self.ep.events.append({"t": round(self.clock.now(), 4), "kind": kind, "generation": self.fence.generation,
                               **detail})

    def trace(self, entry, stamp_s):
        node = self.graph[entry["key"]]
        self.ep.belief_trace.append({"t": float(stamp_s), **entry, "mean": node.pos_mean.round(4).tolist(),
                                     "cov_trace": float(np.trace(node.pos_cov_3x3)),
                                     "generation": self.fence.generation})

    # ------------------------------------------------------------ sensing
    def _sync_robot_belief(self, stamp_s=None):
        if stamp_s is not None and hasattr(self.b, "read_state_at"):
            state = self.b.read_state_at(stamp_s)
        else:
            state = self.b.read_state()
        robot = state.get("robot", {})
        sample_time = state.get("time_s", stamp_s)
        self.graph.update_robot_embodiment(
            sample_time, base_pose=robot.get("base"),
            camera_pose=robot.get("camera_head"), hands=robot.get("hands"),
            phase=state.get("phase") or "", reach_m=self.c.reach_m)
        if "target_mat" in self.graph.objects:
            self.graph.sync_occlusion_edges("target_mat")
        return sample_time, robot.get("hands", {})

    def _hand_spheres(self, sample_time, hands):
        holding = {e.src for e in self.graph.edges if e.rel == "holding"}
        spheres = []
        for side, sample in hands.items():
            key = f"robot/hand_{side}"
            hand = self.graph[key]
            # A delayed frame may predate the graph's newest FK. Use its own
            # wrist sample for masking without rewinding the live graph.
            center = hand.pos_mean if hand.last_seen_t == sample_time else np.asarray(sample["position_m"], float)
            radius = .16 if key in holding or sample.get("opposed_contact") else .11
            spheres.append((center.copy(), radius))
        return spheres

    async def fresh(self):
        """Post-action invariant: a frame exposed after the last action ended."""
        after = self.last_action_end
        if self.async_mode:
            frame = await self.watcher.fresh_frame(after, self.c.fresh_timeout_s)
        else:
            frame = await self.b.capture()
            while frame.stamp_s <= after:
                frame = await self.b.capture()
            self._record_frame(frame)
            self.reflex.tick()          # the baseline's reflex runs only between actions
            await self._drain_reflex()
        ok = frame.stamp_s > after
        self.ep.fresh.append({"action_end_s": None if not np.isfinite(after) else float(after),
                              "frame_s": float(frame.stamp_s), "ok": bool(ok)})
        assert ok, "post-action fresh-frame invariant violated"
        assert_hardware_ready({"tactile_N": frame.tactile_N.tolist(), "base_pose": frame.base_pose.tolist()}, "frame")
        self._sync_robot_belief()
        return frame

    async def ground(self, frame, key, query, along_ray_m=0., reset_after_m=None, geometry=False, *, watch=None):
        """Ground a query in a frame and fuse the best detection into the BeliefGraph. Returns xyz or None.
        With ``geometry`` the fused point is the object's grasp point (top centre at mid-height above its
        measured table top) and the grasp geometry is kept in self.geometry[key]."""
        sample_time, hands = self._sync_robot_belief(frame.stamp_s)
        surface = key == "target_mat"
        spheres = self._hand_spheres(sample_time, hands) if surface else ()
        self.ep.grounder_calls += 1
        generation = self.fence.generation
        detections = await self.grounder.ground(frame, query)
        if not self.fence.current(generation) or (watch is not None and watch != self.watch_query):
            self.ep.fenced += 1
            self.log("fenced_grounding", key=key)
            return None
        node = self.graph.objects.get(key)
        if not np.isfinite(frame.stamp_s) or frame.stamp_s <= self.last_action_end:
            return None
        if node is not None and frame.stamp_s <= node.last_seen_t:
            return None
        if frame.stamp_s <= self._latest_capture.get(key, -np.inf):
            return None
        self._latest_capture[key] = frame.stamp_s
        if self.async_mode:
            self.watcher.gate.accept(frame)
        if not detections:
            return None
        prior = self.geometry.get("target_object", {}).get("surface_z")
        located = localize(frame, detections[0], along_ray_m=along_ray_m,
                           role="support_surface" if surface else "solid_object",
                           surface_z_prior=prior, return_info=True, exclude_spheres=spheres)
        if located is None:
            return None
        xyz, cov, n, info = located
        quality = detections[0].quality(n)
        reference = self.full_view_pixels.get(key, 0)
        # Allow small distant first looks. Once resolved, a fragment is visibility
        # evidence only. Reject before geometry, reset, fusion and shift evaluation.
        collapsed = n < 500 and n < .25 * reference
        sparse_mat = key == "target_mat" and n < 220 <= reference
        occluded = info["occlusion_ratio"] > .25
        if quality["truncated"] or collapsed or sparse_mat or occluded:
            reason = "truncated" if quality["truncated"] else "occluded" if occluded else "support"
            if surface and occluded and node is not None:
                # Expose visibility to the planner without fusing a rejected pose.
                node.occlusion_ratio = info["occlusion_ratio"]
            self._rejected_count += 1
            self._last_vlm_vis = {
                "key": key,
                "query": query,
                "box": quality["box"],
                "label": detections[0].label or query,
                "pixels": int(n),
                "accepted": False,
                "truncated": bool(quality["truncated"]),
                "reason": reason,
                "stamp_s": float(frame.stamp_s),
            }
            if quality["truncated"] or quality["border_clipped"]:
                self._last_truncated[key] = (float(frame.stamp_s), xyz.copy())
            self.log("low_quality_shift", key=key, stamp_s=float(frame.stamp_s), **quality,
                     reference_pixels=reference, candidate=xyz.tolist(), reason=reason, **info)
            return None
        self._last_vlm_vis = {
            "key": key,
            "query": query,
            "box": quality["box"],
            "label": detections[0].label or query,
            "pixels": int(n),
            "accepted": True,
            "truncated": False,
            "reason": "ok",
            "stamp_s": float(frame.stamp_s),
        }
        geom = None
        if not surface and (geometry or key in self.grasp_keys):
            geom = upright_geometry(frame, detections[0])
            if geom is not None:
                xyz = np.asarray(geom["grasp"], float)
        threshold = self.c.shift_tol_m if reset_after_m is None else reset_after_m
        # A resolved height change must not be averaged away by an old low-variance estimate.
        if node is not None and (surface or key == "target_object") and abs(node.pos_mean[2] - xyz[2]) > .05:
            threshold = 0.
        entry = observe(self.graph, ObjectBelief, key, xyz, cov, frame.stamp_s,
                        reset_after_m=threshold)
        if entry["action"] == "rejected":
            return None
        node = self.graph[key]
        node.query, node.label = query, detections[0].label or query
        node.support_px, node.depth_modes, node.occlusion_ratio = n, info["depth_modes"], info["occlusion_ratio"]
        if surface:
            # Repeated views share systematic camera error.
            variance = node.pos_cov_3x3.diagonal()
            node.pos_cov_3x3 += np.diag(np.maximum(SURFACE_VARIANCE_FLOOR - variance, 0.))
            node.role = "support_surface"
            node.affordances.update(("placeable", "support"))
            node.surface_z = float(xyz[2])
            if prior is not None:
                self.graph.remove_edges(key, "supported_by")
                if abs(prior - node.surface_z) <= .05:
                    self.graph.add_edge(BeliefEdge(key, "supported_by", "table_0"))
        elif geom is not None:
            self.geometry[key] = geom
            node.surface_z, node.height_m, node.table_yaw = geom["surface_z"], geom["height_m"], geom["table_yaw"]
            node.affordances.add("graspable")
            if node.retention_state == "free" and not self._manipulating(key):
                self.graph.add_edge(BeliefEdge(key, "supported_by", "table_0"))
        self.full_view_pixels[key] = max(reference, int(n))
        self.trace({**entry, "query": query, **quality, **info, "revision": node.revision,
                    "source": "rgbd"}, frame.stamp_s)
        self._sync_robot_belief()
        await self._validate_goal(key, frame)
        return self.graph[key].pos_mean.copy()

    # ------------------------------------------------------------ hazards
    def _corridor_detector(self, frame):
        if self.inflight is None or self.inflight[1].get("skill") != "walk_to" or self.map is None:
            return None
        goal = np.asarray(self.inflight[1]["xy"], float)
        hit = self._corridor(frame, goal, self.inflight[2])
        if hit is None:
            return None
        return Hazard("obstacle", frame.stamp_s, {"distance_m": hit[0], "points": hit[1]})

    def _corridor(self, frame, goal, static):
        here = frame.base_pose[:2]
        distance = float(np.linalg.norm(goal - here))
        length = min(self.c.stop_ahead_m, distance - .1)
        if length < .5:
            return None
        end = here + (goal - here) / max(distance, 1e-9) * length
        # Holding an object, the hand and the object stand ~0.4-0.6 m ahead of the pelvis in the head camera's
        # view (no hand pose is published to mask them): the corridor then starts beyond that carry zone.
        holding = any(n.contact_confirmed for n in self.graph.objects.values())
        hit = corridor_blocked(frame, here, end, exclude_r=self.c.carry_exclude_m if holding else .45)
        if hit is None:
            return None
        # Only what the map did not already hold when the leg was planned: a person, not a table.
        points = hit[1]
        if static is not None:
            ij = self.map.cell(points)
            points = points[~static[ij[:, 0], ij[:, 1]]]
        if len(points) < 12:
            return None
        along = (points - here) @ ((end - here) / length)
        return float(np.percentile(along, 5)), points

    async def _on_hazard(self, hazard, frame):
        if self.inflight is None:
            return
        await self._preempt(hazard.kind, hazard.stamp_s, frame, hazard.detail)

    async def _preempt(self, reason, stamp_s, frame=None, detail=None):
        async with self._lock:
            if self.inflight is None:
                return None
            self.inflight = None
            self.active_goal = None
            interrupt = await preempt(self.fence, self.b, reason, stamp_s)
            row = asdict(interrupt)
            row["detail"] = {k: v for k, v in (detail or {}).items() if k != "points"}
            if detail and "points" in detail:
                row["blocker_points"] = np.asarray(detail["points"]).round(3).tolist()[:400]
            self.ep.interrupts.append(row)
            self.last_action_end = max(self.last_action_end, interrupt.stop_ack_s)
            self.log("preempt", reason=reason, latency_ms=round(interrupt.interrupt_latency_ms, 1))
            if self.keyframes is not None:
                self.keyframes.request("preempt", interrupt.stop_ack_s, frame, reason=reason)
            return interrupt

    def _on_reflex(self, hazard, state):
        """Inside the 50 Hz tick: a slip squeezes at once; contact while reaching stops the arm."""
        if hazard.kind == "slip":
            self.b.squeeze()
            self.ep.slip_arrests += 1
            self.log("slip_arrest", **hazard.detail)
            for key, node in self.graph.objects.items():
                if node.contact_confirmed:
                    node.retention_state = "uncertain"
                    # A slip moves the object in the hand: widen its belief.
                    node.pos_cov_3x3 = node.pos_cov_3x3 + np.eye(3) * .01 ** 2
            self._sync_robot_belief()
        elif hazard.kind == "contact" and self.inflight is not None \
                and self.inflight[1].get("skill") not in ("pick", "place"):   # their contact is the purpose
            asyncio.ensure_future(self._preempt("contact", hazard.stamp_s, None, hazard.detail))

    async def _drain_reflex(self):
        while not self.reflex.queue.empty():
            hazard = self.reflex.queue.get_nowait()
            if hazard.kind == "contact" and not self.async_mode:
                self.log("contact_seen_between_actions", **hazard.detail)

    async def _grounding_worker(self):
        """Change-gated grounding beside execution: only frames that differ from the last grounded one reach
        the grounder. Both foreground and worker fixes validate the same dispatched goal."""
        while True:
            event = await self.watcher.next_event()
            if self.watch_query is None:
                self.watcher.gate.accept(event.frame)
                continue
            watch = self.watch_query
            key, query, along = watch
            await self.ground(event.frame, key, query, along_ray_m=along, watch=watch)

    async def _validate_goal(self, key, frame):
        snapshot = self.active_goal
        if snapshot is None or snapshot.target_key != key:
            return
        node = self.graph[key]
        check = self.graph.validate_active_goal(snapshot, node)
        if not check["invalidated"]:
            return
        if self._manipulating(key):
            self.log("shift_in_hand", key=key, **check)
            return
        await self._preempt("target_shift", node.last_seen_t, frame,
                            {"key": key, "goal": asdict(snapshot), "revision": node.revision, **check})

    def _retention(self, state, side="right", support=None):
        key = "target_object"
        node = self.graph[key]
        node.retention_state = state
        node.contact_confirmed = state in ("confirmed", "uncertain")
        node.held_by = side if node.contact_confirmed else None
        self.graph.remove_edges(key, "held_by")
        self.graph.remove_edges(key, "supported_by")
        if node.held_by:
            self.graph.add_edge(BeliefEdge(key, "held_by", side))
        elif support:
            self.graph.add_edge(BeliefEdge(key, "supported_by", support))

    def _manipulating(self, key):
        """The inflight pick of `key` has touched it: the object now moves with the hand, so its shift is the
        grasp itself, not a moved target. Normal-force tactile only; the touch latches for the action."""
        goal = self.inflight[1] if self.inflight is not None else {}
        if goal.get("skill") != "pick" or goal.get("target") != key:
            return False
        if goal.get("_touched"):
            return True
        state = self.b.read_state()
        touched = bool(state.get("holding")) or float(np.max(state["tactile_N"], initial=0.)) > self.c.gate.contact_N
        goal["_touched"] = touched
        return touched

    # ------------------------------------------------------------ acting
    async def act(self, goal, target=None):
        """Dispatch one primitive or task goal and wait for its end (or its preemption)."""
        clean = {k: v for k, v in goal.items()}
        assert_hardware_ready(clean, "action goal")
        generation = self.fence.generation
        static = self.map.occupied().copy() if self.map is not None else None
        skill = clean.get("skill")
        snapshot = None
        if skill in ("pick", "place"):
            target = target or ("target_object" if skill == "pick" else "target_mat")
            snapshot = DispatchedGoalSnapshot(str(self.ep.decisions), skill, target, tuple(clean["xyz"]),
                                              clean.get("face"), self.graph[target].revision,
                                              self.clock.now(), self.c.shift_tol_m)
        handle = await self.b.execute(clean)
        self.inflight = (generation, {**clean, "target": target}, static)
        self.active_goal = snapshot
        self.ep.decisions += 1
        try:
            # The worker may have committed a newer fix while awaiting acceptance.
            if snapshot and self.graph[target].revision != snapshot.belief_revision:
                await self._validate_goal(target, None)
            result = await handle.done
        finally:
            if self.inflight is not None and self.inflight[0] == generation:
                self.inflight = None
                self.active_goal = None
        end = float(result.get("end_s", await self.b.now()))
        self.last_action_end = max(self.last_action_end, end)
        preempted = not self.fence.current(generation)
        if preempted:
            result = {**result, "success": False}
        if "target_object" in self.graph.objects:
            if any("OBJECT_LOST" in str(result.get(k)) for k in ("status", "message", "reason", "code")):
                self._retention("lost")
                result = {**result, "success": False}
            elif result.get("success"):
                if skill == "pick":
                    self._retention("confirmed", clean.get("side", "right"))
                elif skill == "place":
                    self._retention("free", support=target)
            if skill in ("pick", "place") or self.graph["target_object"].retention_state == "lost":
                self._sync_robot_belief()
        row = {"skill": clean.get("skill"), "start_s": handle.start_s, "end_s": end, "status": result.get("status"),
               "success": bool(result.get("success")), "generation": generation, "preempted": preempted,
               "message": result.get("message")}
        if snapshot:
            row["snapshot"] = asdict(snapshot)
        self.ep.actions.append(row)
        if not self.async_mode:
            self.reflex.tick()
            await self._drain_reflex()
        return {**result, "preempted": preempted}

    def stage(self, node_id, evidence):
        self.ep.stages.append({"id": node_id, "evidence": evidence, "t": round(self.clock.now(), 3)})

    # ------------------------------------------------------------ mobile helpers (g1)
    def _pose(self, frame):
        return frame.base_pose.copy()

    async def find(self, key, query, along_ray_m=0., rounds=3):
        """Look, then turn toward the most unknown part of the map (active FOV search). After a fruitless
        scan, walk one leg toward the best frontier and scan again."""
        before_t = self.graph[key].last_seen_t if key in self.graph.objects else -np.inf
        start_yaw, looks = None, 0

        def async_hit(pose, round_):
            node = self.graph.objects.get(key)
            if node is None or not node.observed_valid or node.last_seen_t <= before_t:
                return None
            if start_yaw is not None:
                self.ep.found_offset = float(np.angle(np.exp(1j * (pose[2] - start_yaw))))
            self.log("found", key=key, looks=looks, rounds=round_ + 1, source="async_belief")
            return node.pos_mean.copy()

        pose = np.zeros(3)
        for round_ in range(rounds):
            looked = []
            for look in range(self.c.max_looks):
                frame = await self.fresh()
                pose = self._pose(frame)
                start_yaw = pose[2] if start_yaw is None else start_yaw
                self._update_map(frame)
                hit = async_hit(pose, round_)
                if hit is not None:
                    return hit, looks
                looks += 1
                xyz = await self.ground(frame, key, query, along_ray_m)
                if xyz is not None:
                    self.ep.found_offset = float(np.angle(np.exp(1j * (pose[2] - start_yaw))))
                    self.log("found", key=key, looks=looks, rounds=round_ + 1)
                    return xyz, looks
                hit = async_hit(pose, round_)
                if hit is not None:
                    return hit, looks
                looked.append(pose[2])
                trunc = self._last_truncated.get(key)
                if looks == 1 and self.c.search_offset_rad is not None:
                    heading = start_yaw + self.c.search_offset_rad
                    self.log("habit_search_offset", offset=self.c.search_offset_rad)
                elif trunc is not None and trunc[0] >= before_t and round(trunc[0], 4) not in self._centered_marks:
                    t_trunc, cand_xyz = trunc
                    self._centered_marks.add(round(t_trunc, 4))
                    heading = float(np.arctan2(cand_xyz[1] - pose[1], cand_xyz[0] - pose[0]))
                    self.log("center_truncated", key=key, t_trunc=round(t_trunc, 3), heading=round(heading, 3))
                else:
                    heading, gain = self.map.search_heading(pose[:2], pose[2], exclude=looked)
                    if gain < 0:
                        break                 # every heading has been looked along from here
                await self.act(self.spec.primitive_goal("turn_to", yaw=float(heading)))
                hit = async_hit(pose, round_)
                if hit is not None:
                    return hit, looks
            frontier = self.map.select_frontier(pose[:2], min_cells=4)
            if frontier is None:
                break
            path = [np.asarray(w) for w in frontier["plan"].waypoints]
            goal = path[0]
            if np.linalg.norm(goal - pose[:2]) > self.c.leg_m:
                goal = pose[:2] + (goal - pose[:2]) / np.linalg.norm(goal - pose[:2]) * self.c.leg_m
            self.log("explore", frontier=[round(v, 2) for v in frontier["centroid"]], cells=frontier["cells"])
            await self.act(self.spec.primitive_goal("walk_to", xy=goal.tolist()))
            hit = async_hit(pose, round_)
            if hit is not None:
                return hit, looks
        return None, looks

    def _stance(self, target, here, radius=None):
        """A reachable stance stance_m from the target: free map cells with clearance, nearest the robot."""
        radius = radius or self.map.c.robot_radius + self.map.c.margin + .01
        clear = self.map.clearance()
        best, best_d = None, np.inf
        for d in (self.c.stance_m, self.c.stance_m + .1, self.c.stance_m + .2):
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                p = target[:2] + d * np.array([np.cos(a), np.sin(a)])
                if not self.map.inside(p):
                    continue
                ij = tuple(self.map.cell(p))
                if clear[ij] < radius:
                    continue
                cost = np.linalg.norm(p - here[:2]) + .5 * d
                if cost < best_d:
                    best, best_d = p, cost
            if best is not None:
                return best
        return None

    async def approach(self, key, query, along_ray_m=0.):
        """Walk to a stance in front of a belief, re-grounding it from every fresh frame."""
        for leg in range(self.c.max_legs):
            frame = await self.fresh()
            pose = self._pose(frame)
            self._update_map(frame)
            await self.ground(frame, key, query, along_ray_m)
            target = self.graph[key].pos_mean
            to_target = float(np.linalg.norm(target[:2] - pose[:2]))
            if to_target <= self.c.stance_m + .25 or (leg and to_target <= self.c.reach_m):
                face = float(np.arctan2(*(target[:2] - pose[:2])[::-1]))
                if abs(np.angle(np.exp(1j * (face - pose[2])))) > .1:
                    await self.act(self.spec.primitive_goal("turn_to", yaw=face))
                    # A turn can reveal the full mat beyond the previous reach estimate.
                    if key == "target_mat":
                        continue
                return True
            stance = self._stance(target, pose)
            if stance is None:
                self.log("no_stance", key=key)
                return False
            plan = self.map.plan(pose[:2], stance, t=self.clock.now())
            if plan is None or not plan.waypoints:
                self.log("no_path", key=key)
                return False
            waypoint_beliefs(self.graph, ObjectBelief, plan.waypoints, frame.stamp_s, self.map.c.cell)
            path = [np.asarray(w) for w in plan.waypoints]
            while len(path) > 1 and np.linalg.norm(path[0] - pose[:2]) < .35:
                path = path[1:]
            goal = path[0]
            if np.linalg.norm(goal - pose[:2]) > self.c.leg_m:
                goal = pose[:2] + (goal - pose[:2]) / np.linalg.norm(goal - pose[:2]) * self.c.leg_m
            # The baseline checks the corridor only here, before it commits to a leg.
            if not self.async_mode:
                blocked = self._corridor(frame, goal, self.map.occupied().copy())
                if blocked is not None and await self._yield(goal, blocked):
                    continue
            last = len(path) == 1 and np.linalg.norm(goal - path[0]) < .05
            face = float(np.arctan2(*(target[:2] - goal)[::-1])) if last else None
            self.log("leg", leg=leg, mode=plan.mode, to=[round(float(v), 3) for v in goal],
                     clearance_m=round(plan.min_clearance_m, 3))
            result = await self.act(self.spec.primitive_goal("walk_to", xy=goal.tolist(), face=face))
            if result["preempted"] and self.ep.interrupts and self.ep.interrupts[-1]["reason"] == "obstacle":
                await self._yield(goal, None)
        return False

    async def _yield(self, goal, blocked):
        """Hold while the corridor is blocked; after reroute_after_s mark the blocker transient and re-plan.
        Returns True if it held or rerouted (the caller re-plans)."""
        held = False
        while True:
            frame = await self.fresh()
            hit = blocked if blocked is not None else self._corridor(frame, np.asarray(goal), self.map.occupied().copy())
            blocked = None
            decision = self.policy.decide(None if hit is None else hit[0], frame.stamp_s)
            if decision == "go":
                if held:
                    self.log("corridor_clear")
                return held
            if decision == "reroute":
                self.map.mark_transient(hit[1], frame.stamp_s)
                self.policy.blocked_since = None
                self.log("reroute", distance_m=round(hit[0], 2))
                return True
            if not held:
                self.log("yield", distance_m=round(hit[0], 2))
            held = True
            self.last_action_end = frame.stamp_s
            await self.clock.sleep(.2)

    # ------------------------------------------------------------ plans
    def colour(self):
        return parse_fetch_place_goal(self.b.instruction).target_query.split()[0]

    @staticmethod
    def _clear_reach_face(frame, xyz, surface_z, face0):
        """Minimize observed clutter in the right hand sweep and approach corridor."""
        pts = frame.points().reshape(-1, 3)
        delta = pts[:, :2] - xyz[:2]
        radius = np.linalg.norm(delta, axis=1)
        near = (pts[:, 2] > surface_z + .02) & (radius > .05) & (radius < .26)
        dx, dy = delta[near].T

        def cost(face):
            c, s = np.cos(face), np.sin(face)
            x, y = c * dx + s * dy, -s * dx + c * dy
            blocked = np.zeros(len(x), bool)
            for x0, x1, y0, y1 in REACH_ZONES:
                blocked |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            return np.count_nonzero(blocked)

        spread = (0., .25, -.25, .5, -.5)
        return min((face0 + offset for offset in spread), key=cost)

    async def _pick(self, frame, key, xyz, shape):
        if self.keyframes is not None:
            self.keyframes.request("pick", frame.stamp_s, frame)
        geom = self.geometry.get(key)
        here = frame.base_pose[:2]
        bearing = float(np.arctan2(xyz[1] - here[1], xyz[0] - here[0]))
        pick = {"xyz": xyz.tolist(), "face": bearing}
        if geom is not None:    # the measured table top and its edge, as the native program uses them
            pick.update(surface_z=geom["surface_z"], face=facing(geom["table_yaw"], bearing),
                        object_yaw=geom["yaw"] if shape == "block" else None)
            pick["face"] = self._clear_reach_face(frame, xyz, geom["surface_z"], pick["face"])
        self.log("pick_goal", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in pick.items()
                                 if k != "xyz"}, xyz=[round(v, 3) for v in pick["xyz"]],
                 height_m=None if geom is None else round(geom["height_m"], 3))
        return await self.act(self.spec.primitive_goal("pick", **pick), target=key)

    async def _place(self, frame, key, mat):
        payload = self.graph["target_object"]
        if payload.retention_state == "uncertain" and self.b.read_state().get("holding"):
            self._retention("confirmed", payload.held_by)
            self._sync_robot_belief()
        ready, reasons = self.graph.check_preconditions("place", key)
        if not ready:
            return {"success": False, "message": ", ".join(reasons)}
        place_xyz = [float(mat[0]), float(mat[1]), float(mat[2])]   # a point on the mat surface (M.place)
        here = frame.base_pose[:2]
        bearing = float(np.arctan2(mat[1] - here[1], mat[0] - here[0]))
        place_face = facing(table_yaw_at(frame, place_xyz), bearing)
        if self.keyframes is not None:
            self.keyframes.request("place", frame.stamp_s, frame)
        return await self.act(self.spec.primitive_goal("place", xyz=place_xyz, face=place_face), target=key)

    async def _look_again(self, key, query, along=0.):
        # The worker may already have consumed the latest watcher frame.
        if self.async_mode and key in self._latest_capture:
            await self.watcher.fresh_frame(self._latest_capture[key], self.c.fresh_timeout_s)
        frame = await self.fresh()
        return frame, await self.ground(frame, key, query, along)

    async def fetch_place(self):
        try:
            goal = parse_fetch_place_goal(self.b.instruction)
        except ValueError as error:
            return {"success": False, "message": str(error)}
        planner = GraphPlanner(max_place_attempts=self.c.max_replace, reach_m=self.c.reach_m)
        self.grasp_keys.add(goal.target_key)
        frame = await self.fresh()
        self.map = OccupancyMap(frame.base_pose[:2])
        self.last_action_end = frame.stamp_s - 1e-6
        picks = places = reacquires = step_idx = 0
        completed = set()

        def milestone(name, evidence):
            if name not in completed:
                self.stage(name, evidence)
                completed.add(name)

        while step_idx < 16:
            self._sync_robot_belief()
            step = planner.decide(goal, self.graph, pick_attempts=picks, place_attempts=places,
                                  reacquire_attempts=reacquires)
            key = step.target_key
            self.ep.plan_trace.append(dict(step=step_idx, action=step.action, target_key=key,
                                           reason=step.reason,
                                           graph_revision=sum(n.revision for n in self.graph.objects.values()),
                                           edges=[asdict(e) for e in self.graph.edges]))
            step_idx += 1
            if step.action == "done":
                return {"success": True}
            if step.action == "abort":
                return {"success": False, "message": step.reason}

            surface = step.role == "support_surface"
            along = 0. if surface else .03
            if step.action == "find":
                found, looks = await self.find(key, step.query, along)
                if found is None:
                    if surface:
                        return {"success": False, "message": "no mat in view"}
                    reacquires += 1
                    continue
                milestone("perceive_mat" if surface else "perceive_object",
                          {"xyz": found.round(3).tolist(), "looks": looks})
                self.watch_query = (key, step.query, along)
                continue

            node = self.graph[key]
            milestone("perceive_mat" if surface else "perceive_object",
                      {"xyz": node.pos_mean.round(3).tolist(), "looks": 0})
            if step.action == "approach":
                if not await self.approach(key, step.query, along):
                    return {"success": False, "message": f"approach {key} failed"}
                continue

            if step.action == "pick":
                milestone("approach_object", {"belief_cov_trace": float(np.trace(node.pos_cov_3x3))})
                frame, seen = await self._look_again(key, step.query, .03)
                if seen is None:
                    self.graph.mark_unobserved(key, "not_visible_before_pick")
                    reacquires += 1
                    continue
                if np.linalg.norm(seen[:2] - frame.base_pose[:2]) > self.c.reach_m:
                    continue
                picks += 1
                picked = await self._pick(frame, key, seen, goal.shape)
                if node.retention_state == "lost":
                    return {"success": False, "message": "OBJECT_LOST"}
                if picked.get("success"):
                    if node.retention_state == "free":
                        self._retention("confirmed")
                    self._sync_robot_belief()
                    milestone("pick", {"message": picked.get("message", "")})
                    self.watch_query = (goal.destination_key, goal.destination_query, 0.)
                continue

            for _ in range(2):
                frame, mat = await self._look_again(key, step.query)
                if mat is not None:
                    break
            if mat is None:
                self.graph.mark_unobserved(key, "destination_occluded")
                clipped = self._last_truncated.get(key)
                if step.action == "reobserve" or (clipped and clipped[0] >= node.last_seen_t):
                    continue
                return {"success": False, "message": "no fresh clear mat observation"}
            if step.action == "reobserve" or np.linalg.norm(mat[:2] - frame.base_pose[:2]) > self.c.reach_m:
                continue
            places += 1
            placed = await self._place(frame, key, mat)
            if placed.get("success"):
                self._retention("free", support=key)
                self.graph.add_edge(BeliefEdge(goal.target_key, "placed_on", key))
                self._sync_robot_belief()
                milestone("place", {"xyz": mat.tolist()})
            elif self.graph[goal.target_key].retention_state == "lost" or not placed.get("preempted"):
                return {"success": False, "message": placed.get("message")}
            else:
                self.log("replace", attempt=places)
        return {"success": False, "message": "planner step limit reached"}

    async def press_button(self):
        frame = await self.fresh()
        self.last_action_end = frame.stamp_s - 1e-6
        xyz = await self.ground(frame, "button", "magenta button")
        if xyz is None:
            return {"success": False, "message": "no button in view"}
        self.stage("perceive_button", {"xyz": xyz.round(3).tolist()})
        top = self.graph["button"].pos_mean.copy()
        down = [1., 0., 0., 0.]
        reached = await self.act(self.spec.primitive_goal("reach_pose", side="right", xyz=(top + [0, 0, .06]).tolist(),
                                                          xyzw=down, seconds=1.5), target="button")
        if not reached.get("success"):
            return {"success": False, "message": "reach failed"}
        frame = await self.fresh()
        await self.ground(frame, "button", "magenta button")
        self.stage("reach", {"belief": self.graph["button"].pos_mean.round(3).tolist()})
        pressed = await self.act(self.spec.primitive_goal("press_until_click", side="right", direction=[0, 0, -1],
                                                          click_N=2.5, max_travel=.1), target="button")
        await self.act(self.spec.primitive_goal("home", seconds=1.5))
        if pressed.get("success"):
            self.stage("press", {"clicked": True})
        return {"success": bool(pressed.get("success"))}

    async def delegated(self, task_id):
        """The simulator's own task program under supervision: stop on contact, retry once."""
        frame = await self.fresh()
        self.last_action_end = frame.stamp_s - 1e-6
        for attempt in range(2):
            result = await self.act(self.spec.task_goal(task_id, finish=False))
            if result.get("success"):
                self.stage("run_program", {"attempt": attempt + 1})
                return {"success": True}
            if not result["preempted"]:
                return {"success": False, "message": result.get("message")}
            await self.fresh()
        return {"success": False, "message": "program preempted twice"}

    # ------------------------------------------------------------ episode
    def plan_kind(self, task_id):
        return "primitive" if self.spec.native(task_id) in PRIMITIVE_PLANS else "delegated"

    async def run(self, task_id):
        native = self.spec.native(task_id)
        wall = time.perf_counter()
        t0 = await self.b.now()
        if self.async_mode:
            self._tasks = [self.watcher.start(), self.reflex.start(),
                           asyncio.ensure_future(self._grounding_worker())]
        try:
            if self.plan_kind(task_id) == "delegated":
                body = self.delegated(task_id)
            elif native == "press_button":
                body = self.press_button()
            else:
                body = self.fetch_place()
            # The budget is robot time: a live world can run well below real time (OVRTX rendering).
            work = asyncio.ensure_future(body)
            done = False
            while not done and await self.b.now() - t0 < self.c.episode_timeout_s:
                done, outcome = await wait_first(self.clock, asyncio.shield(work), 1.)
            if not done:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
                try:                    # leave the robot stopped, not finishing a goal nobody waits for
                    await self.b.stop()
                except Exception as error:
                    self.log("stop_failed", error=str(error))
                outcome = {"success": False, "message": "episode timeout"}
            if self.keyframes is not None:
                frame = self.watcher.latest if self.async_mode else None
                self.keyframes.request("episode_end", await self.b.now(), frame)
        finally:
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
        return self.report(task_id, outcome, await self.b.now() - t0, time.perf_counter() - wall)

    def report(self, task_id, outcome, duration_s, wall_s):
        latencies = [i["interrupt_latency_ms"] for i in self.ep.interrupts]
        stop_wall = [i["stop_wall_ms"] for i in self.ep.interrupts]
        beliefs = {k: {"mean": n.pos_mean.round(4).tolist(), "cov_diag": np.diag(n.pos_cov_3x3).tolist(),
                       "contact_confirmed": bool(n.contact_confirmed), "retention_state": n.retention_state,
                       "held_by": n.held_by, "role": n.role, "revision": n.revision}
                   for k, n in self.graph.objects.items()}
        out = {
            "task": task_id, "robot": self.spec.name, "mode": self.c.mode, "plan": self.plan_kind(task_id),
            "executive_success": bool(outcome.get("success")), "message": outcome.get("message"),
            "duration_s": float(duration_s), "wall_s": float(wall_s),
            "interrupts": self.ep.interrupts, "interrupt_latency_ms": latencies,
            "interrupt_latency_ms_mean": float(np.mean(latencies)) if latencies else None,
            "stop_wall_ms": stop_wall, "generation": self.fence.generation,
            "fresh_frame_invariant": {"checks": len(self.ep.fresh), "all_ok": all(f["ok"] for f in self.ep.fresh),
                                      "rows": self.ep.fresh[-50:]},
            "grounder_calls": self.ep.grounder_calls, "decisions": self.ep.decisions,
            "fenced_results": self.ep.fenced, "slip_arrests": self.ep.slip_arrests,
            "watcher": self.watcher.stats() if self.async_mode else None,
            "reflex": self.reflex.stats(), "actions": self.ep.actions, "events": self.ep.events,
            "stages": self.ep.stages, "belief_trace": self.ep.belief_trace, "beliefs": beliefs,
            "plan_trace": self.ep.plan_trace, "graph_summary": self.graph.to_planner_summary(),
            "found_offset_rad": self.ep.found_offset,
            "occupancy": self.map.record(self.clock.now()) if self.map is not None else None,
        }
        return out


def task_graph_nodes(spec, task_id, plan):
    """Task DAG for the Kinex task_graph device."""
    native = spec.native(task_id)
    if plan == "delegated":
        stages = [("run_program", f"Run {native} under supervision", "program result and stop/slip log")]
    elif native == "press_button":
        stages = [("perceive_button", "Ground the button in RGB-D", "button xyz from depth+FK"),
                  ("reach", "Reach above the button", "re-grounded button belief"),
                  ("press", "Press until the click", "click reported by force")]
    else:
        stages = [("perceive_object", "Ground the object", "object xyz from depth+FK"),
                  ("approach_object", "Walk to a stance", "belief covariance at the stance"),
                  ("pick", "Grasp", "GRASP_CONFIRMED from tactile"),
                  ("perceive_mat", "Ground the mat", "mat xyz from depth+FK"),
                  ("place", "Place on the mat", "placed xyz")]
    nodes, previous = [], None
    for node_id, title, evidence in stages:
        nodes.append({"id": node_id, "title": title, "expected_evidence": evidence,
                      "depends_on": [previous] if previous else [],
                      "invariants": ["onboard sensing only", "fresh frame after each action"]})
        previous = node_id
    return nodes
