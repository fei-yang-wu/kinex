"""Generate local base maneuvers or evaluate supplied spatial paths for one ready subgoal."""
import math

from .spatial import angle, evaluate, ground_clearance, separating_translation, xy
from .state import Store, context, fields, lookup, number, require, service, text


def maneuvers(scene, target, face, limits):
    """Roll out simple SE(2) motion sequences. All speeds are nominal, supplied by the adapter."""
    fields(limits, "radius_m forward_m_s lateral_m_s yaw_rad_s max_step_m max_turn_rad settle_s", "backward_m_s forward_steer_rad")
    for key, value in limits.items():
        require(number(value) > 0 or key in ("lateral_m_s", "backward_m_s", "settle_s"), "invalid motion limits")
    start, yaw = scene["base_xy_m"], scene["yaw_rad"]
    dx, dy = target[0] - start[0], target[1] - start[1]
    along = dx * math.cos(face) + dy * math.sin(face)
    across = -dx * math.sin(face) + dy * math.cos(face)
    routes = {}

    def route(name, travel_yaw, moves, departure=None):
        position, heading = (departure["end_xy_m"] if departure else start), yaw
        steps = [departure] if departure else []
        for gait, amount in [("turn", travel_yaw), *moves, ("turn", face)]:
            if gait == "turn":
                rotation = angle(amount - heading)
                if abs(rotation) < .08:
                    continue
                # Blend small steering corrections into a forward leg only
                # when the adapter advertises it and the approach has room.
                steer = min(limits.get("forward_steer_rad", 0.), limits["max_turn_rad"])
                if (not steps and moves and moves[0][0] == "forward" and moves[0][1] >= .25
                        and abs(rotation) <= steer):
                    margin = min(moves[0][1], limits["max_step_m"]) * abs(math.sin(rotation))
                    clearance = ground_clearance(scene, position, target, limits["radius_m"] + margin)
                    if clearance is None or clearance > 0:
                        continue
                end, end_yaw = position, angle(amount)
                seconds = abs(rotation) / limits["yaw_rad_s"]
            else:
                if abs(amount) < .05:
                    continue
                # The controller regulates yaw to the leg's specified heading while translating.
                lateral = gait == "side"
                end_yaw = angle(travel_yaw)
                bearing = end_yaw + (math.pi / 2 if lateral else 0.)
                end = [position[0] + amount * math.cos(bearing), position[1] + amount * math.sin(bearing)]
                speed = "lateral_m_s" if lateral else "backward_m_s" if amount < 0 else "forward_m_s"
                seconds = abs(amount) / limits[speed]
                if lateral:
                    gait = "left" if amount > 0 else "right"
                elif amount < 0:
                    gait = "backward"
            clearance = ground_clearance(scene, position, end, limits["radius_m"])
            steps.append(dict(gait=gait, end_xy_m=end, yaw_rad=end_yaw, clearance_m=clearance,
                              nominal_s=seconds + limits["settle_s"]))
            position, heading = end, end_yaw
        routes[name] = dict(steps=steps, nominal_s=sum(s["nominal_s"] for s in steps),
                            feasible=all(s.get("separating") or s["clearance_m"] is None
                                         or s["clearance_m"] > 0 for s in steps),
                            residual_m=math.dist(position, target))

    distance = math.hypot(dx, dy)
    if distance < .08:
        route("face", face, [])
    else:
        route("direct", math.atan2(dy, dx), [("forward", distance)])
        # Keep the final orientation when a small overshoot requires backing up.
        # Compare both orders, including their swept footprints. Reverse motion
        # must be advertised by the adapter and fit within one bounded prefix.
        reverse = limits.get("backward_m_s", 0.) > 0 and -limits["max_step_m"] <= along <= -.05
        if reverse and abs(across) < .05:
            route("reverse", face, [("forward", along)])
        if limits["lateral_m_s"] and (along > -.05 or reverse) and abs(across) >= .05:
            route("lateral_first", face, [("side", across), ("forward", along)])
            if abs(along) >= .05:
                route("reverse_first" if reverse else "forward_first", face, [("forward", along), ("side", across)])
        # A scan may finish close to a table. A turn there is still blocked.
        # Offer one straight, bounded exit along the measured heading,
        # followed by the normal sweep for the entire remaining route.
        if not any(r["feasible"] for r in routes.values()):
            ux, uy = math.cos(yaw), math.sin(yaw)
            projection = dx * ux + dy * uy
            backward = projection < 0 and limits.get("backward_m_s", 0.) > 0
            length = max(-limits["max_step_m"] if backward else 0., min(limits["max_step_m"], projection))
            end = [start[0] + length * ux, start[1] + length * uy]
            radius = limits["radius_m"]
            if abs(length) >= .08 and separating_translation(scene, start, end, radius):
                gait = "backward" if backward else "forward"
                step = dict(gait=gait, end_xy_m=end, yaw_rad=yaw, separating=True,
                            clearance_m=ground_clearance(scene, start, end, radius),
                            exit_clearance_m=ground_clearance(scene, end, end, radius),
                            nominal_s=abs(length) / limits[gait + "_m_s"] + limits["settle_s"])
                remaining = math.dist(end, target)
                bearing = math.atan2(target[1] - end[1], target[0] - end[0]) if remaining >= .05 else face
                route("depart", bearing, [("forward", remaining)], step)
                if backward and limits["lateral_m_s"] and abs(projection - length) < .05:
                    lateral = -dx * uy + dy * ux
                    route("depart_side", yaw, [("side", lateral)], step)
    return routes


def prefix(scene, step, limits):
    """Clip the first leg to the controller's commitment limits. Replan the remainder from feedback."""
    start, yaw = scene["base_xy_m"], scene["yaw_rad"]
    end = step["end_xy_m"]
    length = math.dist(start, end)
    if length > limits["max_step_m"]:
        end = [x + (y - x) * limits["max_step_m"] / length for x, y in zip(start, end)]
    turn = angle(step["yaw_rad"] - yaw)
    bound = limits["max_turn_rad"]
    return dict(gait=step["gait"], end_xy_m=end, yaw_rad=angle(yaw + max(-bound, min(bound, turn))))


class Device:
    def __init__(self, workspace):
        self.workspace = workspace
        self.store = Store(workspace, "planner/plan.json")

    @service
    def snapshot(self):
        """Get current episode, frame, intent, belief and scene revisions and last plan revision."""
        token, _, _ = context(self.workspace)
        return dict(context=token, revision=self.store.read()["revision"])

    def _scene(self, expected, node_id, scope):
        current, graph, scene = context(self.workspace)
        require(current == expected, "stale planning context")
        require(scope == scene.get("scope", "volume"), "planning scope does not match scene")
        node = lookup(graph["nodes"], node_id)
        done = {n["id"] for n in graph["nodes"] if n["status"] == "done"}
        require(node["status"] in ("pending", "ready", "running") and done.issuperset(node["depends_on"]),
                "subgoal not ready")
        return scene

    @service
    def plan_base(self, expected, node_id, revision, goal_xy_m, goal_yaw_rad, limits):
        """Generate and score base motions against ground returns, then expose only the first bounded command."""
        scene = self._scene(expected, node_id, "ground_returns")
        goal, face = xy(goal_xy_m), angle(goal_yaw_rad)
        scores = maneuvers(scene, goal, face, limits)
        chosen = min((k for k, v in scores.items() if v["feasible"]),
                     key=lambda k: scores[k]["nominal_s"], default=None)
        steps = scores[chosen]["steps"] if chosen else []
        command = prefix(scene, steps[0], limits) if steps else None
        with self.store.update(revision) as plan:
            require(expected == context(self.workspace)[0], "context changed during planning")
            plan.clear()
            plan.update(revision=revision, context=expected, node_id=node_id, scope="ground_returns",
                        goal_xy_m=goal, goal_yaw_rad=face, start_yaw_rad=scene["yaw_rad"],
                        selected=chosen, scores=scores, command=command, unseen_space_unresolved=True,
                        points_m=[[*scene["base_xy_m"], 0.], [*command["end_xy_m"], 0.]] if command else [])
        return plan

    @service
    def plan(self, expected, node_id, candidates, half_extents_m, revision, scope="volume"):
        """Supply snapshot.context, subgoal ID, named paths of XYZ metres, half extents, and plan revision."""
        scene = self._scene(expected, node_id, scope)
        require(isinstance(candidates, dict) and candidates, "need named candidates")
        scores = {text(name): evaluate(scene, path, half_extents_m) for name, path in candidates.items()}
        first = next(iter(candidates.values()))
        require(all(path[0] == first[0] and path[-1] == first[-1] for path in candidates.values()),
                "alternatives must share endpoints")
        selected = min((key for key in scores if scores[key]["feasible"]),
                       key=lambda key: scores[key]["distance_m"], default=None)
        with self.store.update(revision) as plan:
            require(expected == context(self.workspace)[0], "context changed during planning")
            plan.clear()
            plan.update(revision=revision, context=expected, node_id=node_id, scope=scope, selected=selected, scores=scores,
                        half_extents_m=half_extents_m, points_m=candidates[selected] if selected else [])
        return plan
