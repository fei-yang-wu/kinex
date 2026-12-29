import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experimental.lib.task_graph import ComposerOutcome, SkillComposer, StageSpec, read_graph, ready_nodes


class Snapshots(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        environment = patch.dict(os.environ, KINEX_WORKSPACE=directory.name)
        environment.start()
        self.addCleanup(environment.stop)

    def write(self, nodes):
        file = self.workspace / "task-graph" / "graph.json"
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps({"revision": 7, "nodes": nodes}))
        return file

    def test_missing_snapshot(self):
        self.assertEqual(read_graph(), {"revision": 0, "nodes": []})
        self.assertEqual(ready_nodes(), [])
        self.assertEqual(list(self.workspace.iterdir()), [])
        del os.environ["KINEX_WORKSPACE"]
        with self.assertRaises(RuntimeError):
            read_graph()

    def test_ready_order_and_dependencies(self):
        nodes = [{"id": "seen", "depends_on": [], "status": "done", "evidence": {"pose": [1, 2, 3]}}]
        for status in ("blocked", "running", "ready", "failed", "pending", "stale"):
            nodes.append({"id": status, "depends_on": ["seen"], "status": status})
        nodes.append({"id": "place", "depends_on": ["seen", "pending"], "status": "ready"})
        file = self.write(nodes)
        before = file.read_bytes()
        snapshot = read_graph()
        self.assertEqual(snapshot, {"revision": 7, "nodes": nodes})
        self.assertEqual(ready_nodes(snapshot), ["blocked", "ready", "pending"])
        self.assertEqual(ready_nodes(), ready_nodes(snapshot))
        self.assertEqual(file.read_bytes(), before)

    def test_reject_corrupt_or_unverified_dependencies(self):
        for nodes in ([{"id": "a", "depends_on": ["a"], "status": "pending"}],
                      [{"id": "a", "depends_on": ["missing"], "status": "pending"}],
                      [{"id": "a", "depends_on": [], "status": "done", "evidence": {}}]):
            self.write(nodes)
            with self.assertRaises(ValueError):
                ready_nodes()


class Composition(unittest.TestCase):
    def test_recover_advance_and_complete(self):
        composer = SkillComposer([StageSpec("locate", 1), StageSpec("place", 1)])
        self.assertEqual(composer.transition("locate", "retry", reason="occluded"),
                         ComposerOutcome("locate", "retry", "locate", 1, "occluded"))
        observed = {"center": [0.2, 0.3, 0.4]}
        self.assertEqual(composer.transition("locate", "completed", evidence=observed),
                         ComposerOutcome("locate", "advanced", "place", 2, "", observed))
        self.assertEqual(composer.transition("place", "retry").attempt, 1)
        event = composer.transition("place", "completed", evidence="bin supports part")
        self.assertEqual((event.status, event.attempt, event.next_stage), ("done", 2, None))
        with self.assertRaises(RuntimeError):
            composer.transition("place", "retry")

    def test_exhausted_budgets_do_not_advance(self):
        for retries in (0, 2):
            composer = SkillComposer([StageSpec("observe", retries), StageSpec("move")])
            for _ in range(retries):
                self.assertEqual(composer.transition("observe", "retry").status, "retry")
            event = composer.transition("observe", "retry", reason="occluded")
            self.assertEqual((event.status, event.attempt, composer.current), ("failed", retries + 1, None))
            self.assertIn("budget exhausted", event.reason)
            with self.assertRaises(RuntimeError):
                composer.transition("observe", "retry")

    def test_only_observed_completion_can_advance(self):
        composer = SkillComposer([StageSpec("observe", 2), StageSpec("move")])
        for evidence in (None, "  ", {}, []):
            with self.assertRaises(ValueError):
                composer.transition("observe", "completed", evidence=evidence)
        with self.assertRaises(ValueError):
            composer.transition("move", "completed", evidence="too early")
        with self.assertRaises(ValueError):
            composer.transition("observe", "submitted")
        event = composer.transition("observe", "failed", reason="unknown command state")
        self.assertEqual((event.status, event.attempt, event.next_stage), ("failed", 1, None))

    def test_invalid_sequences_and_budgets(self):
        for retries in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                StageSpec("pick", retries)
        for stages in ([], [StageSpec("pick"), StageSpec("pick")]):
            with self.assertRaises(ValueError):
                SkillComposer(stages)


if __name__ == "__main__":
    unittest.main()
