"""Known geometry, missing data and normalized-gradient update regressions."""
import unittest
import numpy as np
from wt901_viz.madgwick import MadgwickBackend
from wt901_viz.so3_filter import rotation_step


class MadgwickTests(unittest.TestCase):
    def test_arbitrary_initial_mount_and_relative_yaw(self):
        for up in ([0, 1, 0], [0, 0, -1], np.array([1, 2, 3])/np.sqrt(14)):
            f = MadgwickBackend(beta=0)
            f.update(0, np.asarray(up)*90, up)
            np.testing.assert_allclose(f.rotation, np.eye(3), atol=1e-12)
            for i in range(1, 101):
                f.update(i*.01, np.asarray(up)*90, up)
            np.testing.assert_allclose(f.rotation, rotation_step(np.asarray(up)*np.pi/2), atol=4e-5)
            np.testing.assert_allclose(f.rotation.T@f.up, up, atol=1e-10)

    def test_zero_gyro_corrects_tilt_without_nonfinite_zero_gradient(self):
        f = MadgwickBackend()
        f.update(0, [0, 0, 0], [0, 0, 1])
        f.quaternion = np.array([np.cos(.2), np.sin(.2), 0, 0])
        for i in range(1, 501):
            f.update(i*.01, [0, 0, 0], [0, 0, 1])
        error = np.arccos(np.clip((f.rotation.T@f.up)[2], -1, 1))
        self.assertLess(error, .003)
        np.testing.assert_allclose(f.rotation.T@f.rotation, np.eye(3), atol=1e-12)

    def test_gradient_matches_numerical_objective_derivative(self):
        f = MadgwickBackend(beta=.1)
        f.update(0, [0, 0, 0], [0, 0, 1])
        q = np.array([.9, .1, .2, .3]); q /= np.linalg.norm(q)
        f.quaternion = q.copy()
        a = np.array([.2, -.1, .97]); a /= np.linalg.norm(a)
        def objective(p):
            w,x,y,z = p
            residual = np.array([2*(x*z-w*y), 2*(w*x+y*z), 1-2*(x*x+y*y)])-a
            return .5*residual@residual
        basis = np.eye(4)*1e-6
        gradient = np.array([(objective(q+e)-objective(q-e))/2e-6 for e in basis])
        expected = q-.1*.01*gradient/np.linalg.norm(gradient)
        expected /= np.linalg.norm(expected)
        f.update(.01, [0, 0, 0], a)
        np.testing.assert_allclose(f.quaternion, expected, atol=1e-12)

    def test_gap_hold_invalid_data_and_zero_acc_gyro_only(self):
        f = MadgwickBackend()
        f.update(0, [0, 0, 90], [0, 0, 1])
        f.update(.01, [0, 0, 90], [0, 0, 0])
        before = f.rotation.copy()
        np.testing.assert_allclose(f.update(.56, [0, 0, 90], [0, 0, 1]), before)
        self.assertEqual(f.gap_count, 1)
        f.update(.57, [0, 0, 90], [0, 0, 0])
        self.assertFalse(np.allclose(f.rotation, before))
        for at,g,a in [(.57, [0]*3, [0,0,1]), (.6, [np.nan,0,0], [0,0,1])]:
            with self.assertRaises(ValueError): f.update(at,g,a)
        self.assertEqual(f.previous_time, .57)
        for beta in (-1, float('nan')):
            with self.assertRaises(ValueError): MadgwickBackend(beta)


if __name__ == '__main__': unittest.main()
