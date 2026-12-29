"""Kinex workspaces for evaluation runs and continual-learning Habit reuse across episodes.

  --clean                 a fresh workspace per episode: nothing carries over.
  --persist-workspace D   one workspace for every episode: beliefs reset per
                          episode, while priors, the habit registry, outcomes
                          and the task graph history persist.

The standalone evaluator calls the same device implementations in process
for episode bookkeeping. The live Kinex workspace exposes their ROS services.

Learning loop per (robot, task, mode): the first successful episode registers
a candidate habit and saves its prior (where the target was found, the stance,
the gate thresholds). A later successful episode on another seed is a
held-out success: it is recorded and the candidate is promoted. An active
habit's prior seeds the next episode's search. Outcomes use the executive's
onboard verdict (grasp confirmed by tactile, place completed), never the
SIMULATION-ONLY judge, so the habit loop sees no privileged state.
"""
import shutil
import time
from pathlib import Path

from hardware import assert_hardware_ready
from kinex_lib import ROOT  # initializes the checkout import path
from experimental.devices.belief import Device as Belief
from experimental.devices.habit import Device as Habit
from experimental.devices.task_graph import Device as TaskGraph

HERE = Path(__file__).resolve().parent
ENTRY = "programs/agentic_newton/agentic_episode.py"


class KinexWorkspace:
    def __init__(self, directory, persistent):
        self.directory = Path(directory).resolve()
        self.persistent = persistent
        self.kinex = self.directory / ".kinex"
        self.kinex.mkdir(parents=True, exist_ok=True)
        self.belief = Belief(self.kinex)
        self.habit = Habit(self.kinex)
        self.graph = TaskGraph(self.kinex)

    @classmethod
    def clean(cls, root, name):
        folder = Path(root) / name
        if folder.exists():
            shutil.rmtree(folder)
        return cls(folder, persistent=False)

    @classmethod
    def persist(cls, folder):
        return cls(folder, persistent=True)

    def snapshot(self):
        memory = self.belief.inspect()
        return {"episode": {"revision": memory["episode_revision"], "beliefs": memory["beliefs"]},
                "priors": self.belief.query_priors(), "registry": self.habit.registry.read(),
                "graph": self.graph.inspect()}

    def outcomes(self):
        return self.habit.outcomes.read()["outcomes"]

    def install_entry(self):
        target = self.kinex / ENTRY
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / "agentic_episode.py", target)
        return target


def habit_id(robot, native, mode):
    return f"agentic-{robot}-{native}-{mode}".replace("_", "-")


class ContinualLearner:
    """Begin/end bookkeeping of one episode in a workspace."""

    def __init__(self, workspace, spec, task_id, mode, seed, episode_id):
        self.ws, self.spec, self.task_id, self.mode, self.seed = workspace, spec, task_id, mode, seed
        self.native = spec.native(task_id)
        self.id = habit_id(spec.name, self.native, mode)
        self.prior_id = f"{self.id}-prior"
        self.episode_id = episode_id
        self.habit = None
        self.prior = None

    def begin(self, nodes, objective):
        """Reset episode beliefs, save the task graph and find this task's habit and prior."""
        self.ws.install_entry()
        self.ws.belief.reset_episode(self.ws.belief.inspect()["episode_revision"], self.episode_id)
        graph = {"task_id": self.episode_id, "objective": objective, "nodes": nodes}
        self.ws.graph.save(graph, self.ws.graph.inspect()["revision"])
        snap = self.ws.snapshot()
        self.start = snap
        self.history_revision = self.ws.habit.inspect()["outcomes_revision"]
        self.habit = next((h for h in snap["registry"]["habits"] if h["id"] == self.id), None)
        self.prior = next((p for p in snap["priors"]["priors"] if p["id"] == self.prior_id), None)
        reuse = self.habit is not None and self.habit["status"] in ("active", "candidate") and self.prior is not None
        params = dict(self.prior["prior_data"]) if reuse else {}
        assert_hardware_ready(params, "habit prior")
        return {"habit_id": self.id, "habit_status": self.habit["status"] if self.habit else None,
                "habit_version": self.habit["version"] if self.habit else None, "reused": reuse, "params": params,
                "registry_revision": snap["registry"]["revision"]}

    def end(self, report):
        """Persist beliefs, evidence, the outcome and the habit's next state."""
        now = time.time()
        success = bool(report["executive_success"])
        observations = []
        for key, value in report["beliefs"].items():
            if key.startswith("visnav/waypoint/"):
                continue
            record = {"xyz": value["mean"], "cov_diag": value["cov_diag"], "contact_confirmed": value["contact_confirmed"]}
            observations.append({
                "key": f"agentic.{key}", "value": assert_hardware_ready(record, "belief"), "kind": "env",
                "source": "onboard_rgbd+fk", "frame": "world", "stamp_s": now, "confidence": .8})
        if report.get("occupancy"):
            occupancy = assert_hardware_ready(report["occupancy"], "occupancy belief")
            observations.append({
                "key": "visnav.occupancy", "value": occupancy, "kind": "env", "source": "onboard_rgbd+fk+odometry",
                "frame": "world", "stamp_s": now, "confidence": .7})
        stages = assert_hardware_ready(report["stages"], "task evidence")
        revision = self.start["episode"]["revision"]
        graph_revision = self.start["graph"]["revision"]
        for observation in observations:
            revision = self.ws.belief.upsert(observation, revision)["revision"]
        for stage in stages:
            graph_revision = self.ws.graph.record_evidence(
                stage["id"], stage["evidence"], graph_revision)["revision"]
        registry = self.ws.habit
        version = self.start["registry"]["revision"]
        habit = self.habit
        if habit is None or habit["status"] == "demoted":
            if success:
                registry.register(self._candidate(), version)
        else:
            held_out = all(f"seed{self.seed}-" not in source and self.episode_id != source
                           for source in habit["source_episodes"])
            registry.record_outcome(dict(habit_id=self.id, version=habit["version"], episode_id=self.episode_id,
                                         outcome="success" if success else "failed", held_out=held_out,
                                         stamp_s=now), self.history_revision)
            if success and held_out and habit["status"] == "candidate":
                registry.promote(self.id, version)
        if success:
            self.ws.belief.save_prior(self._prior(report), self.start["priors"]["revision"])
        after = next((h for h in registry.inspect()["habits"] if h["id"] == self.id), None)
        return {"habit_status_after": after["status"] if after else None,
                "habit_version_after": after["version"] if after else None,
                "episode_revision": revision, "graph_revision": graph_revision}

    def _candidate(self):
        robot = self.spec.name
        return {
            "id": self.id, "name": f"{self.native} ({self.mode})", "domain": robot,
            "tags": [self.native, self.mode, self.spec.suite(self.task_id)],
            "applies_when": f"{self.task_id} with onboard RGB-D, FK and normal tactile",
            "required_capabilities": [f"{robot}.execute_skill", f"{robot}.robot_state", f"{robot}.stop",
                                      "camera_head.rgbd"],
            "entry": ENTRY,
            "guards": ["onboard sensing only", {"fresh_frame_invariant": True}, {"max_target_shift_m": .7}],
            "source_episodes": [self.episode_id],
            "notes": "agentic_newton executive; the prior seeds the search heading and stance"}

    def _prior(self, report):
        data = {"search_offset_rad": report.get("found_offset_rad"), "stance_m": .6,
                "mode": self.mode, "grounder_calls": report["grounder_calls"]}
        data = {k: v for k, v in data.items() if v is not None}
        assert_hardware_ready(data, "habit prior")
        return {
            "id": self.prior_id, "domain": self.spec.name, "tags": [self.native, self.mode],
            "applies_when": f"{self.task_id} in {self.mode} mode", "prior_data": data,
            "source_episodes": [self.episode_id], "confidence": .6,
            "notes": "search offset relative to the start heading where the object was first grounded"}
