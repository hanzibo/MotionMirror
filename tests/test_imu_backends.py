"""Online frame conventions, causal grid and bounded missing-data handling."""
import unittest
import numpy as np
from wt901_viz.imu_backends import MahonyBackend, VQFBackend, vqf_available
from wt901_viz.so3_filter import rotation_step


class MahonyBackendTests(unittest.TestCase):
    def test_long_gap_holds_instead_of_integrating_missing_motion(self):
        f = MahonyBackend()
        f.update(0, [90, 0, 0], [0, 0, 1])
        f.update(.01, [90, 0, 0], [0, 0, 1])
        before = f.rotation.copy()
        np.testing.assert_allclose(f.update(.56, [90, 0, 0], [0, 0, 1]), before)
        self.assertEqual(f.gap_count, 1)
        f.update(.57, [90, 0, 0], [0, 0, 1])
        self.assertFalse(np.allclose(f.rotation, before))


@unittest.skipUnless(vqf_available(), 'optional VQF is not installed')
class VQFBackendTests(unittest.TestCase):
    def test_vertical_sensor_gauge_is_identity_and_yaw_is_relative(self):
        f = VQFBackend()
        for i in range(101):
            f.update(i*.01, [0, 0, 0], [0, 1, 0])
        np.testing.assert_allclose(f.rotation, np.eye(3), atol=1e-4)
        np.testing.assert_allclose(f.up, [0, 1, 0], atol=1e-4)
        for i in range(101, 201):
            f.update(i*.01, [0, 90, 0], [0, 1, 0])
        np.testing.assert_allclose(f.rotation, rotation_step([0, np.pi/2, 0]), atol=.02)

    def test_short_gap_interpolates_long_gap_holds_and_resume_is_bounded(self):
        f = VQFBackend(.01)
        f.update(0, [0, 0, 90], [0, 0, 1])
        f.update(.01, [0, 0, 90], [0, 0, 1])
        f.update(.05, [0, 0, 90], [0, 0, 1])
        np.testing.assert_allclose(f.rotation, rotation_step([0, 0, np.pi/2*.05]), atol=1e-8)
        before = f.rotation.copy()
        f.update(.60, [0, 0, 90], [0, 0, 1])
        np.testing.assert_allclose(f.rotation, before)
        self.assertEqual(f.gap_count, 1)
        f.update(.61, [0, 0, 90], [0, 0, 1])
        np.testing.assert_allclose(f.rotation, rotation_step([0, 0, np.pi/2*.06]), atol=1e-8)
        with self.assertRaises(ValueError):
            f.update(.61, [0, 0, 0], [0, 0, 1])

    def test_nominal_grid_uses_median_device_time_not_first_missing_packet(self):
        f = VQFBackend()
        for t in [0, .04, *np.arange(.05, .20, .01)]:
            f.update(t, [0, 0, 0], [0, 0, 1])
        self.assertAlmostEqual(f.sample_period_s, .01)
        self.assertIsNotNone(f.up)


if __name__ == '__main__':
    unittest.main()
