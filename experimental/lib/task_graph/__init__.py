"""Read the workspace task graph and compose observed stages with bounded retries.

SkillComposer([StageSpec("locate", max_retries=1), StageSpec("place")]) tracks an
ordered sequence in memory. Call transition(stage_id, event, evidence=..., reason=...)
with completed, retry or failed. Only the task_graph device persists graph changes.
"""
import json
import os
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Literal


def _evidence(value):
    return (isinstance(value, str) and bool(value.strip())) or (isinstance(value, dict) and bool(value))


def read_graph():
    """Read {revision, task_id?, objective?, nodes} inside exec without creating files."""
    workspace = os.environ.get("KINEX_WORKSPACE")
    if not workspace:
        raise RuntimeError("read task graphs inside exec with KINEX_WORKSPACE set")
    file = Path(workspace) / "task-graph" / "graph.json"
    try:
        graph = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"revision": 0, "nodes": []}
    if (not isinstance(graph, dict) or type(graph.get("revision")) is not int
            or graph["revision"] < 0 or not isinstance(graph.get("nodes"), list)):
        raise ValueError(f"invalid task graph: {file}")
    nodes = graph["nodes"]
    dependencies = {node["id"]: node["depends_on"] for node in nodes}
    if len(dependencies) != len(nodes) or any(dep not in dependencies for deps in dependencies.values() for dep in deps):
        raise ValueError("duplicate node ID or unknown dependency")
    TopologicalSorter(dependencies).prepare()
    done = {node["id"] for node in nodes if node["status"] == "done"}
    for node in nodes:
        if node["id"] in done and (not _evidence(node.get("evidence")) or not done.issuperset(node["depends_on"])):
            raise ValueError("completion requires evidence and completed dependencies")
    return graph


def ready_nodes(graph=None):
    """Return dependency-ready IDs in graph order from a read_graph snapshot or the workspace.

    Pending, ready and blocked nodes qualify once all dependencies are done.
    The caller still checks physical preconditions and invariants.
    """
    nodes = (read_graph() if graph is None else graph)["nodes"]
    done = {node["id"] for node in nodes if node["status"] == "done"}
    return [node["id"] for node in nodes if node["status"] in ("pending", "ready", "blocked")
            and done.issuperset(node["depends_on"])]


@dataclass(frozen=True)
class StageSpec:
    """A stage ID and its number of retries after the first attempt."""
    id: str
    max_retries: int = 0

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("expected a stage ID")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")


@dataclass(frozen=True)
class ComposerOutcome:
    """Result for the reported attempt and the next stage, if any."""
    stage_id: str
    status: Literal["advanced", "retry", "done", "failed"]
    next_stage: str | None
    attempt: int
    reason: str
    evidence: str | dict | None = None


class SkillComposer:
    """Track an ordered sequence of observed stages without dispatching or replaying actions."""

    def __init__(self, stages):
        self._stages = tuple(stages)
        if not self._stages or len({stage.id for stage in self._stages}) != len(self._stages):
            raise ValueError("expected a nonempty sequence of unique stages")
        self._index = 0
        self._attempt = 1

    @property
    def current(self):
        """ID awaiting an observation, or None after a terminal outcome."""
        if self._index == len(self._stages):
            return None
        return self._stages[self._index].id

    def transition(self, stage_id, event, *, evidence=None, reason=""):
        """Report completed with evidence, retry after recovery, or failed to stop immediately."""
        if self.current is None:
            raise RuntimeError("composition has ended")
        if stage_id != self.current:
            raise ValueError(f"expected stage {self.current}")
        stage = self._stages[self._index]
        attempt = self._attempt
        if event == "completed":
            if not _evidence(evidence):
                raise ValueError("completion requires a nonblank observation or nonempty evidence object")
            self._index += 1
            self._attempt = 1
            status = "done" if self.current is None else "advanced"
        elif event == "retry" and attempt <= stage.max_retries:
            self._attempt += 1
            status = "retry"
        elif event in ("retry", "failed"):
            self._index = len(self._stages)
            status = "failed"
            if event == "retry":
                reason = f"retry budget exhausted: {reason}" if reason else "retry budget exhausted"
        else:
            raise ValueError("expected completed, retry or failed")
        return ComposerOutcome(stage_id, status, self.current, attempt, reason, evidence)
