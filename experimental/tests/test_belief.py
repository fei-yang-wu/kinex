import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experimental.lib import belief


class Estimation(unittest.TestCase):
    def setUp(self):
        self.graph = belief.BeliefGraph(process_noise=0.01)
        self.obj = belief.ObjectBelief("box", [1, 0, 2], np.diag([1, 2, 3]))
        self.graph.add(self.obj)

    def test_pose_and_contact(self):
        obj = self.obj
        self.assertTrue(self.graph.observe_visual("box", [3, 4, 6], np.diag([1, 2, 3]), 5,
                                                  orn_quat=[0, 0, 1, 0], orn_var=1))
        np.testing.assert_allclose(obj.pos_mean, [2, 2, 4])
        np.testing.assert_allclose(obj.pos_cov_3x3, np.diag([0.5, 1, 1.5]))
        np.testing.assert_allclose(obj.orn_quat, np.sqrt(0.5) * np.array([0, 0, 1, 1]))
        self.assertFalse(self.graph.observe_visual("box", [0, 0, 0], 1, 5))
        self.assertFalse(self.graph.observe_visual("box", [0, 0, 0], 1, 6, occlusion_fraction=0.26))
        self.graph.observe_contact("box", [4, 0, 2], obj.pos_cov_3x3)
        np.testing.assert_allclose(obj.pos_mean, [3, 1, 3])
        self.assertTrue(obj.contact_confirmed)
        self.graph.release("box")
        self.assertFalse(obj.contact_confirmed)

    def test_predict_quarter_turn_xyzw(self):
        np.testing.assert_array_equal(self.obj.orn_quat, [0, 0, 0, 1])
        tilted = belief.ObjectBelief("tilted", [1, 0, 2], 1, orn_quat=[1, 0, 0, 1])
        self.graph.add(tilted)
        self.graph.predict(1, rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(self.obj.orn_quat, np.sqrt(0.5) * np.array([0, 0, 1, 1]), atol=1e-14)
        # A frame rotation acts on the left: Rz(90) Rx(90).
        np.testing.assert_allclose(tilted.orn_quat, [0.5, 0.5, 0.5, 0.5], atol=1e-14)

    def test_predict_half_turn_xyzw(self):
        tilted = belief.ObjectBelief("tilted", [1, 0, 2], 1, orn_quat=[1, 0, 0, 1])
        self.graph.add(tilted)
        self.graph.predict(1, rotation=[[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        np.testing.assert_allclose(self.obj.orn_quat, [0, 1, 0, 0], atol=1e-14)
        np.testing.assert_allclose(tilted.orn_quat, np.sqrt(0.5) * np.array([0, 1, -1, 0]), atol=1e-14)

    def test_hinge_and_prediction(self):
        for axis, origin in [([0, 1, 0], [0, 0, 1]), ([0, -1, 0], [2, 5, 1])]:
            self.graph.observe_hinge("box", axis, origin, axis_var=1, origin_var=1)
        self.graph.predict(2, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [2, 0, 0])
        np.testing.assert_allclose(self.obj.pos_mean, [2, 1, 2])
        np.testing.assert_allclose(self.obj.pos_cov_3x3, np.diag([2.02, 1.02, 3.02]))
        np.testing.assert_allclose(self.obj.hinge_origin, [2, 1, 1])
        np.testing.assert_allclose(self.obj.hinge_axis, [-1, 0, 0])
        self.graph.observe_parameter("box", "mass", 2.5, 4)
        self.assertEqual((self.obj.mass_mean, self.obj.mass_var), (2, 2))

    def test_visibility_and_motion(self):
        camera, target = [0, 0, 0], [0, 0, 2]
        self.assertEqual(belief.capsule_occlusion(camera, target, 0.1, [([0, 0, 1], [0, 1, 1], 0.2)]), 1)
        self.assertEqual(belief.capsule_occlusion(camera, target, 0.1, [([0, 0, 3], [0, 1, 3], 0.2)]), 0)
        covariance = belief.stereo_motion_covariance([0.12, 0.16, 0], [0.12, 0.16, 0])
        direction = [0.6, 0.8, 0]
        np.testing.assert_allclose(covariance, 0.08**2 * np.outer(direction, direction))
        with self.assertRaises(ValueError):
            self.graph.observe_visual("box", target, np.diag([1, 0, 1]), 1)

    def test_missing_workspace_files_are_inert(self):
        with tempfile.TemporaryDirectory() as directory:
            os.environ["KINEX_WORKSPACE"] = directory
            self.assertEqual(belief.read_episode(), {"revision": 0, "beliefs": []})
            self.assertEqual(belief.read_priors(), {"revision": 0, "priors": []})
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
