"""Pure fetch/place decisions from observable Kinex beliefs and bounded retry counts."""
from dataclasses import dataclass
import re
from typing import Literal

from grounding import PALETTE
from kinex_lib import BeliefGraph


@dataclass(frozen=True)
class GoalSpec:
    target_key: str
    target_query: str
    destination_key: str
    destination_query: str
    shape: str


def parse_fetch_place_goal(instruction: str) -> GoalSpec:
    words = re.findall(r"[a-z]+", instruction.lower())
    destination = next((w for w, noun in zip(words, words[1:]) if noun == "mat" and w in PALETTE), "teal")
    colour = next((w for w in words if w in PALETTE and w not in ("teal", destination)), None)
    if colour is None:
        raise ValueError(f"no object colour in the instruction {instruction!r}")
    shape = next((w for w in words if w in ("block", "cylinder")), "block")
    return GoalSpec("target_object", f"{colour} {shape}", "target_mat", f"{destination} mat", shape)


@dataclass(frozen=True)
class PlanStep:
    action: Literal["find", "approach", "pick", "reobserve", "place", "done", "abort"]
    target_key: str | None = None
    query: str | None = None
    role: str = "solid_object"
    reason: str = ""


@dataclass(frozen=True)
class GraphPlanner:
    max_pick_attempts: int = 2
    max_place_attempts: int = 3
    max_reacquire: int = 1
    reach_m: float = .85

    def decide(self, goal: GoalSpec, graph: BeliefGraph, *, pick_attempts: int = 0,
               place_attempts: int = 0, reacquire_attempts: int = 0) -> PlanStep:
        target, dest = goal.target_key, goal.destination_key
        edges = {(e.src, e.rel, e.dst) for e in graph.edges}
        if (target, "placed_on", dest) in edges:
            return PlanStep("done", dest, reason="placed_on_destination")

        obj = graph.objects.get(target)
        holding = any(src.startswith("robot/hand_") and rel == "holding" and dst == target
                      for src, rel, dst in edges)
        if obj is not None and obj.retention_state in ("confirmed", "uncertain"):
            holding = True
        key, query, role = ((dest, goal.destination_query, "support_surface") if holding
                            else (target, goal.target_query, "solid_object"))
        node = graph.objects.get(key)
        if node is None or not node.observed_valid:
            if holding:
                return PlanStep("find", key, query, role, "destination_missing")
            if reacquire_attempts > self.max_reacquire:
                return PlanStep("abort", reason="target_object_lost")
            return PlanStep("find", key, query, role, "target_missing_or_unobserved")

        if holding and place_attempts >= self.max_place_attempts:
            return PlanStep("abort", reason="place_attempts_exhausted")
        if not holding and pick_attempts >= self.max_pick_attempts:
            return PlanStep("abort", reason="pick_attempts_exhausted")

        reachable = ("robot/base", "within_reach", key) in edges
        if not holding and "robot/base" not in graph.objects:
            # Legacy ego-frame graphs use the origin as the robot position.
            reachable = reachable or node.pos_mean[:2] @ node.pos_mean[:2] <= self.reach_m ** 2
        if not reachable:
            reason = "destination_out_of_reach" if holding else "target_out_of_reach"
            return PlanStep("approach", key, query, role, reason)
        if not holding:
            return PlanStep("pick", key, query, role, "target_in_reach_hand_free")
        ok, blockers = graph.check_preconditions("place", dest)
        if not ok and "target_occluded" in blockers:
            return PlanStep("reobserve", key, query, role, "destination_occluded")
        return PlanStep("place", key, query, role, "holding_and_destination_ready")
