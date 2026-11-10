"""Offline experiment constraints, independent of ROS/device connections."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize import least_squares

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
spec = importlib.util.spec_from_file_location('comparison', PROJECT/'tools/compare_x1_retarget.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def test_priority_respects_best_local_elbow_corridor_and_step(self):
        urdf = PROJECT.parent/'urdf-model/pkg_robot_model/urdf/pkg_robot_model.urdf'
        for side in ('left', 'right'):
            model = comparison.PoEArmKinematics(urdf, side)
            previous = np.array([.2, -.15, .1, .4, 0., 0.])
            _, elbow, wrist = model.points(previous)
            # Move wrist substantially without moving the elbow target.
            wrist = wrist + np.array([.025, .01, .015])
            q, ok = comparison.experiment(model, elbow, wrist, previous, 80., .1, 'elbow_priority')
            self.assertTrue(ok)
            self.assertLessEqual(np.max(np.abs(q-previous)), .100001)
            self.assertLessEqual(np.linalg.norm(model.points(q)[1]-elbow), .002001)

    def test_all_experiments_bound_unreachable_target_and_remain_finite(self):
        urdf = PROJECT.parent/'urdf-model/pkg_robot_model/urdf/pkg_robot_model.urdf'
        model = comparison.PoEArmKinematics(urdf, 'left')
        for mode in comparison.MODES[1:]:
            q, _ = comparison.experiment(model, np.array([2., 3., 4.]),
                np.array([-2., 4., 3.]), np.zeros(6), 20., .02, mode)
            self.assertTrue(np.isfinite(q).all())
            self.assertLessEqual(np.max(np.abs(q)), .020001)


class TurningPointTests(unittest.TestCase):
    def test_hysteresis_ignores_jitter_but_records_real_returns(self):
        spec = importlib.util.spec_from_file_location('motion', PROJECT/'tools/analyze_x1_joint_motion.py')
        motion = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(motion)
        self.assertEqual(motion.turning_points([0,0,0]), [])
        self.assertEqual(motion.turning_points([0,1,2,3,4]), [])
        self.assertEqual(motion.turning_points([0,.1,-.1,.2,-.2]), [])
        self.assertEqual(motion.turning_points([0,4,3,0,1,4,0]), [1,3,5])
