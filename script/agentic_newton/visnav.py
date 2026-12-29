"""Onboard RGB-D occupancy and frontier mapping with a clearance-aware A* waypoint planner.

Inputs are onboard only: registered depth placed in the world by the camera's
forward-kinematics pose and the base odometry (sensors.RGBDFrame). The map
starts unknown. There is no floor plan, object pose or object identity.

  OccupancyMap.update(frame)   log-odds update: depth points 8 cm-1.7 m above the
                               floor are hits; seen floor and the cells a ray
                               crosses below 0.3 m before its end are free. The robot's own
                               body (within self_exclude_m of the base) is skipped.
  mark_transient(points, t)    moving obstacles (a person in the corridor) block
                               for ttl seconds and then fade, so a crossing does
                               not leave a permanent wall.
  frontiers()                  free cells next to unknown cells, clustered.
  plan(start, goal)            A* over 8-connected cells. Cells closer than the
                               inflation radius to an occupied cell are blocked;
                               cells within pref_clear_m cost more (corridor
                               centring); unknown cells cost unknown_cost
                               (optimistic). If nothing passes at the nominal
                               margin, a doorway pass retries at the bare robot
                               radius and reports mode 'doorway'.
  search_heading()             active FOV scan: the heading whose view wedge holds
                               the most unknown cells.
  corridor_blocked()           depth points standing in the corridor ahead.
  YieldPolicy                  hold while the corridor is blocked; after
                               reroute_after_s, mark the blocker transient and
                               re-plan around it.
"""
import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class MapConfig:
    cell: float = .10
    size_m: float = 16.
    z_obstacle: tuple = (.08, 1.7)
    floor_tol: float = .03
    carve_below_m: float = .3
    max_range: float = 5.
    l_hit: float = .85
    l_free: float = -.4
    l_min: float = -2.
    l_max: float = 3.5
    occ_thr: float = .6
    free_thr: float = -.3
    robot_radius: float = .28
    margin: float = .10
    pref_clear_m: float = .65
    w_clear: float = 2.
    unknown_cost: float = 1.3
    self_exclude_m: float = .45
    stride: int = 2
    max_points: int = 6000            # depth samples per update (the stride grows with the image)
    transient_ttl_s: float = 3.


@dataclass
class Plan:
    waypoints: list
    cost: float
    mode: str                 # nominal | doorway | goal_moved
    min_clearance_m: float
    goal: list = field(default_factory=list)


class OccupancyMap:
    def __init__(self, centre_xy, config=None):
        self.c = config or MapConfig()
        n = int(round(self.c.size_m / self.c.cell))
        self.origin = np.asarray(centre_xy, float)[:2] - self.c.size_m / 2
        self.logodds = np.zeros((n, n))
        self.transient_until = np.full((n, n), -np.inf)
        self.updates = 0

    # ---------------------------------------------------- cells
    @property
    def shape(self):
        return self.logodds.shape

    def cell(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.c.cell).astype(int)
        return np.clip(ij, 0, self.shape[0] - 1)

    def inside(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.c.cell)
        return np.all((ij >= 0) & (ij < self.shape[0]), axis=-1)

    def centre(self, ij):
        return self.origin + (np.asarray(ij, float) + .5) * self.c.cell

    def occupied(self, t=None):
        occ = self.logodds > self.c.occ_thr
        if t is not None:
            occ |= self.transient_until > t
        return occ

    def free(self):
        return self.logodds < self.c.free_thr

    def unknown(self):
        return ~self.occupied() & ~self.free()

    # ---------------------------------------------------- updates
    def update(self, frame, base_xy=None, self_exclude_m=None):
        c = self.c
        base_xy = frame.base_pose[:2] if base_xy is None else np.asarray(base_xy, float)
        stride = max(c.stride, int(np.ceil(np.sqrt(frame.K.width * frame.K.height / c.max_points))))
        pts = frame.points(stride).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(1)]
        eye = frame.eye[:2]
        reach = np.linalg.norm(pts[:, :2] - eye, axis=1)
        pts, reach = pts[reach < c.max_range], reach[reach < c.max_range]
        excl = c.self_exclude_m if self_exclude_m is None else float(self_exclude_m)
        own = np.linalg.norm(pts[:, :2] - base_xy, axis=1) < excl
        z = pts[:, 2]
        hit = (z > c.z_obstacle[0]) & (z < c.z_obstacle[1]) & ~own
        floor = np.abs(z) < c.floor_tol
        ends = pts[hit | floor]
        # Free space: a ray proves a column empty only where it passes low. Cells the 3D ray crosses below
        # carve_below_m, short of its end point, are free (a ray over a low obstacle proves nothing).
        if len(ends):
            eye3 = frame.eye
            length = np.linalg.norm(ends[:, :2] - eye, axis=1)
            k = int(np.ceil(length.max() / (c.cell * .5))) + 1
            s = np.linspace(0, 1, k)[None, :, None]
            stop = np.clip(1 - c.cell * .75 / np.maximum(length, 1e-6), 0, 1)[:, None, None]
            samples = (eye3 + (ends[:, None, :] - eye3) * s * stop).reshape(-1, 3)
            samples = samples[(samples[:, 2] < c.carve_below_m) & self.inside(samples[:, :2])][:, :2]
            free = np.unique(self.cell(samples), axis=0) if len(samples) else np.zeros((0, 2), int)
        else:
            free = np.zeros((0, 2), int)
        hits = np.unique(self.cell(pts[hit][:, :2]), axis=0) if hit.any() else np.zeros((0, 2), int)
        hit_mask = np.zeros(self.shape, bool)
        hit_mask[hits[:, 0], hits[:, 1]] = True
        free_mask = np.zeros(self.shape, bool)
        free_mask[free[:, 0], free[:, 1]] = True
        if floor.any():
            fl = self.cell(pts[floor][:, :2])
            free_mask[fl[:, 0], fl[:, 1]] = True
        free_mask &= ~hit_mask
        self.logodds[hit_mask] += c.l_hit
        self.logodds[free_mask] += c.l_free
        np.clip(self.logodds, c.l_min, c.l_max, out=self.logodds)
        self.updates += 1
        return {"hits": int(hit_mask.sum()), "free": int(free_mask.sum())}

    def mark_transient(self, points_xy, t, ttl_s=None, radius_m=.25):
        ttl_s = self.c.transient_ttl_s if ttl_s is None else ttl_s
        pts = np.atleast_2d(np.asarray(points_xy, float))
        r = int(np.ceil(radius_m / self.c.cell))
        for ij in np.unique(self.cell(pts), axis=0):
            lo, hi = np.maximum(ij - r, 0), np.minimum(ij + r + 1, self.shape[0])
            block = self.transient_until[lo[0]:hi[0], lo[1]:hi[1]]
            np.maximum(block, t + ttl_s, out=block)

    # ---------------------------------------------------- queries
    def clearance(self, t=None):
        """Distance (m) from each cell centre to the nearest occupied cell."""
        occ = self.occupied(t)
        if not occ.any():
            return np.full(self.shape, np.inf)
        return ndimage.distance_transform_edt(~occ) * self.c.cell

    def frontiers(self, min_cells=3):
        free, unknown = self.free(), self.unknown()
        near_unknown = ndimage.binary_dilation(unknown, structure=ndimage.generate_binary_structure(2, 1))
        edge = free & near_unknown
        labels, n = ndimage.label(edge, structure=np.ones((3, 3)))
        out = []
        for k in range(1, n + 1):
            cells = np.argwhere(labels == k)
            if len(cells) >= min_cells:
                out.append({"centroid": self.centre(cells.mean(0)).tolist(), "cells": int(len(cells))})
        return sorted(out, key=lambda f: -f["cells"])

    def select_frontier(self, start, min_cells=3, gain=.05, min_distance_m=1.):
        """The frontier with the lowest path cost minus gain per cell; None when the map is closed. Frontiers
        within min_distance_m are the camera's own near-field blind spot and are skipped."""
        best, best_score = None, np.inf
        for f in self.frontiers(min_cells):
            if np.linalg.norm(np.asarray(f["centroid"]) - np.asarray(start, float)[:2]) < min_distance_m:
                continue
            plan = self.plan(start, f["centroid"])
            if plan is None or not plan.waypoints:
                continue
            score = plan.cost * self.c.cell - gain * f["cells"]
            if score < best_score:
                best, best_score = {**f, "plan": plan}, score
        return best

    def plan(self, start, goal, t=None, inflate=None):
        """Waypoints from start to goal (world xy). Tries the nominal margin, then the doorway radius."""
        nominal = self.c.robot_radius + self.c.margin if inflate is None else inflate
        for radius, mode in ((nominal, "nominal"), (self.c.robot_radius, "doorway")):
            plan = self._astar(start, goal, t, radius)
            if plan is not None:
                if mode == "doorway" and plan.mode == "nominal":
                    plan.mode = "doorway"
                return plan
            if inflate is not None:
                break
        return None

    def _astar(self, start, goal, t, radius):
        c = self.c
        clear = self.clearance(t)
        blocked = clear < radius
        s, g = tuple(self.cell(start)), tuple(self.cell(goal))
        blocked[s] = False
        mode = "nominal"
        labels, _ = ndimage.label(~blocked, structure=np.ones((3, 3)))
        if labels[g] != labels[s] or blocked[g]:
            reach = np.argwhere(labels == labels[s])
            if len(reach) <= 1:
                return None
            alt = tuple(reach[np.argmin(np.linalg.norm(reach - np.array(g), axis=1))])
            # A goal on or next to an obstacle (a table edge, a pad) is approached as close as clearance allows.
            if np.linalg.norm(self.centre(alt) - np.asarray(goal, float)[:2]) > radius + 2 * c.cell:
                return None
            g, mode = alt, "goal_moved"
        unknown = self.unknown()
        penalty = 1 + c.w_clear * np.clip((c.pref_clear_m - clear) / c.pref_clear_m, 0, 1)
        penalty = np.where(unknown, penalty * c.unknown_cost, penalty)
        n = self.shape[0]
        steps = [(1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.),
                 (1, 1, 2 ** .5), (1, -1, 2 ** .5), (-1, 1, 2 ** .5), (-1, -1, 2 ** .5)]
        cost, parent, heap = {s: 0.}, {s: None}, [(0., s)]
        goal_ij = np.array(g)
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == g:
                break
            for di, dj, w in steps:
                k = (cur[0] + di, cur[1] + dj)
                if not (0 <= k[0] < n and 0 <= k[1] < n) or blocked[k]:
                    continue
                new = cost[cur] + w * penalty[k]
                if new < cost.get(k, np.inf):
                    cost[k], parent[k] = new, cur
                    heapq.heappush(heap, (new + float(np.linalg.norm(np.array(k) - goal_ij)), k))
        if g not in parent:
            return None
        path, cur = [], g
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path = path[::-1]
        along = min(float(clear[p]) for p in path[1:]) if len(path) > 1 else float(clear[s])
        keep = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._line_clear(clear, path[i], path[j], max(radius, min(along, c.pref_clear_m))):
                j -= 1
            keep.append(path[j])
            i = j
        points = [self.centre(p).tolist() for p in keep[1:]]
        if points and mode != "goal_moved":
            points[-1] = list(np.asarray(goal, float)[:2])
        return Plan(points, float(cost[g]), mode, along, list(self.centre(g)))

    @staticmethod
    def _line_clear(clear, a, b, radius):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
        for t in np.linspace(0, 1, n):
            i, j = int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t))
            if clear[i, j] < radius:
                return False
        return True

    def search_heading(self, xy, yaw, fov_rad=np.radians(80.), reach_m=5., candidates=12, exclude=(),
                       exclude_rad=np.radians(35.)):
        """Active FOV search: the heading (rad) whose view wedge covers the most unknown cells, skipping
        headings within exclude_rad of one already looked along. Returns (heading, gain); gain -1 when
        every candidate was excluded."""
        unknown = self.unknown()
        cells = np.argwhere(unknown)
        rel = self.centre(cells) - np.asarray(xy, float)[:2] if len(cells) else np.zeros((0, 2))
        dist = np.linalg.norm(rel, axis=1)
        bearing = np.arctan2(rel[:, 1], rel[:, 0])
        best, best_gain = float(yaw), -1
        for k in range(candidates):
            h = yaw + 2 * np.pi * k / candidates
            if any(abs(np.angle(np.exp(1j * (h - e)))) < exclude_rad for e in exclude):
                continue
            off = np.abs(np.angle(np.exp(1j * (bearing - h))))
            gain = int(((off < fov_rad / 2) & (dist < reach_m)).sum())
            # Prefer small turns on ties.
            if gain > best_gain or (gain == best_gain and abs(np.angle(np.exp(1j * (h - yaw)))) <
                                    abs(np.angle(np.exp(1j * (best - yaw))))):
                best, best_gain = float(np.angle(np.exp(1j * h))), gain
        return best, best_gain

    # ---------------------------------------------------- belief records
    def record(self, stamp_s):
        """JSON belief value (kind env) of the tri-state map: run-length encoded 0 unknown, 1 free, 2 occupied."""
        state = np.zeros(self.shape, np.int8)
        state[self.free()] = 1
        state[self.occupied()] = 2
        flat = state.ravel()
        change = np.flatnonzero(np.diff(flat)) + 1
        starts = np.r_[0, change]
        runs = [[int(flat[s]), int(e - s)] for s, e in zip(starts, np.r_[change, flat.size])]
        return {"origin_xy": self.origin.tolist(), "cell_m": self.c.cell, "shape": list(self.shape),
                "rle": runs, "stamp_s": float(stamp_s), "source": "onboard_rgbd+fk+odometry",
                "free_cells": int((state == 1).sum()), "occupied_cells": int((state == 2).sum())}


def waypoint_beliefs(graph, belief_cls, waypoints, stamp_s, cell_m=.1, drift_m=.05):
    """Replace the graph's visnav waypoint nodes (id visnav/waypoint/k) with the plan's waypoints."""
    for key in [k for k in graph.objects if k.startswith("visnav/waypoint/")]:
        del graph.objects[key]
    var = cell_m ** 2 / 12 + drift_m ** 2
    for k, xy in enumerate(waypoints):
        node = belief_cls(f"visnav/waypoint/{k}", np.array([xy[0], xy[1], 0.]), np.diag([var, var, 1e-4]),
                          articulation_type="waypoint")
        node.last_seen_t = float(stamp_s)
        graph.add(node)
    return len(waypoints)


def corridor_blocked(frame, start, end, half_width=.35, z_range=(.15, 1.9), exclude_r=.45, min_points=12,
                     stride=2):
    """Distance along start->end (world xy) to the nearest depth point standing in the corridor, or None."""
    pts = frame.points(stride).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    pts = pts[(pts[:, 2] > z_range[0]) & (pts[:, 2] < z_range[1])][:, :2]
    start, end = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    axis /= length
    rel = pts - start
    along = rel @ axis
    across = np.abs(rel @ np.array([-axis[1], axis[0]]))
    inside = (along > exclude_r) & (along < length) & (across < half_width)
    if np.count_nonzero(inside) < min_points:
        return None
    return float(np.percentile(along[inside], 5)), pts[inside]


@dataclass
class YieldPolicy:
    stop_ahead_m: float = 1.3
    reroute_after_s: float = 2.5
    blocked_since: float | None = None

    def decide(self, hit, t):
        """hit: corridor distance or None. Returns go | yield | reroute."""
        if hit is None or hit > self.stop_ahead_m:
            self.blocked_since = None
            return "go"
        if self.blocked_since is None:
            self.blocked_since = t
        return "reroute" if t - self.blocked_since >= self.reroute_after_s else "yield"
