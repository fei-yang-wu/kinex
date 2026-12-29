import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experimental.lib import habit


class Guards(unittest.TestCase):
    def test_clearance_radius(self):
        for clearance in (None, -0.1, 0.25):
            self.assertEqual(habit.clearance_radius(clearance), 0.7)
        self.assertAlmostEqual(habit.clearance_radius(0.525), 1.85)
        self.assertEqual(habit.clearance_radius(np.inf), 3)
        with self.assertRaises(ValueError):
            habit.clearance_radius(np.nan)
        with self.assertRaises(ValueError):
            habit.clearance_radius(0.5, open_m=0.25)

    def test_correlated_whitening_and_boundary(self):
        # Cholesky factor [[2, 0], [1, 1]] maps white [3, 0] to [6, 3].
        monitor = habit.InnovationMonitor([1, -1], [[4, 2], [2, 2]], threshold=3)
        self.assertIsNone(monitor.check([7, 2]))
        event = monitor.check([7, 3])
        self.assertIsInstance(event, habit.Surprise)
        self.assertEqual(event.diagnostic["m2"], 10)
        self.assertEqual(event.diagnostic["threshold"], 3)
        self.assertEqual(monitor.check([np.nan, 0]).reason, "invalid_measurement")
        with self.assertRaises(ValueError):
            monitor.check([1, 2, 3])

    def test_invalid_calibration(self):
        for cov in ([[1, 1], [1, 1]], [[4, 2], [0, 4]], [[1, 0], [0, np.inf]], np.eye(3)):
            with self.assertRaises(ValueError):
                habit.InnovationMonitor([0, 0], cov)
        with self.assertRaises(ValueError):
            habit.InnovationMonitor([0, 0], np.eye(2), threshold=0)

    def test_guarded_completion(self):
        values = [[0.2, 0.1], [0.4, 0.2]]
        monitor = habit.InnovationMonitor([0, 0], np.eye(2), habit.clearance_radius(0.3))
        result = habit.run_guarded(lambda i: (i == 1, values[i]), monitor.check, 2)
        self.assertEqual(result, {"status": "done", "steps": 2, "result": values[-1], "surprise": None})

    def test_surprise_overrides_completion_and_stops_immediately(self):
        values = [[0.1, 0.1], [0, 4]]
        monitor = habit.InnovationMonitor([0, 0], np.eye(2))
        result = habit.run_guarded(lambda i: (i == 1, values[i]), monitor.check, 5)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["status"], "surprise")
        self.assertEqual(result["result"], values[-1])
        self.assertEqual(result["surprise"]["reason"], "outside_tube")
        self.assertEqual(json.loads(json.dumps(result))["surprise"]["diagnostic"]["m2"], 16)

    def test_bounded_runner_requires_explicit_completion(self):
        step = lambda i: (False, {"pose": [0, 1, 2]})
        result = habit.run_guarded(step, lambda value: None, 3)
        self.assertEqual(result["status"], "surprise")
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["surprise"]["reason"], "guard_timeout")
        with self.assertRaises(ValueError):
            habit.run_guarded(step, lambda value: None, 0)
        with self.assertRaises(TypeError):
            habit.run_guarded(step, lambda value: True, 3)

    def test_discovery_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            os.environ["KINEX_WORKSPACE"] = directory
            self.assertEqual(habit.read_registry(), {"revision": 0, "habits": []})
            self.assertEqual(habit.match_habits(), [])
            self.assertEqual(list(Path(directory).iterdir()), [])
            root = Path(directory) / "habit"
            root.mkdir()
            (root / "registry.json").write_text('{"revision": 1, "habits": {}}')
            with self.assertRaises(ValueError):
                habit.read_registry()


if __name__ == "__main__":
    unittest.main()
