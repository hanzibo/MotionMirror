import unittest
from types import SimpleNamespace

import numpy as np

from optusbproj_ubuntu.sam_visual_preview import JOINTS
from optusbproj_ubuntu.visual_pose_filter import GATE_VERSION
from optusbproj_ubuntu.vrm_live import LiveVrmMotion


class LiveVrmMotionTest(unittest.TestCase):
    def test_crouch_uses_floor_normal_and_lift_releases_only_one_foot(self):
        for gated in (False, True):
            with self.subTest(gated=gated):
                self.exercise_floor_contact(gated)

    def exercise_floor_contact(self, gated):
        up = np.array([0., -0.8, -0.6])
        ground = np.array([0., 1., 2.])
        floor = (up, float(up @ ground))
        tracker = LiveVrmMotion()
        stamp = 0

        def update(drop=0., lift=0., toe_shift=0., interval_ns=100_000_000):
            nonlocal stamp
            stamp += interval_ns
            points = np.tile(ground, (70, 1))
            points[[5, 9, 15], 0] = -.2
            points[[6, 10, 18], 0] = .2
            points[15] += lift * up
            points[15, 0] += toe_shift
            joints = np.tile(ground, (127, 1))
            joints[JOINTS["pelvis"]] += (.8 - drop) * up
            estimate = SimpleNamespace(captured_mono_ns=stamp, diagnostics={
                "pred_cam_t": np.zeros(3),
                "raw_mhr70": points,
                "raw_mhr127": joints,
                "raw_mhr127_rotations": np.tile(np.eye(3), (127, 1, 1)),
            })
            if gated:
                translation = .45 * up
                estimate.diagnostics['raw_mhr70'] = points + translation
                estimate.diagnostics['visual_pose_filter'] = {
                    'version': 1, 'algorithm': GATE_VERSION, 'source_ns': stamp,
                    'camera_translation_m': translation,
                    'landmarks_local_m': points - translation,
                    'pelvis_camera_m': joints[JOINTS['pelvis']],
                }
            return tracker.update(estimate, floor)[0]

        for _ in range(25):
            standing = update()
        self.assertAlmostEqual(standing["pelvis_height"], 0.)
        self.assertEqual(standing["support"], [True, True])

        # One large horizontal outlier must not release a planted foot.
        spike = update(toe_shift=.04, interval_ns=33_000_000)
        self.assertEqual(spike["support"], [True, True])

        crouch = update(drop=.24)
        self.assertAlmostEqual(crouch["pelvis_height"], -.3)
        self.assertAlmostEqual(crouch["x"], 0.)
        self.assertAlmostEqual(crouch["z"], 0.)
        self.assertEqual(crouch["support"], [True, True])

        lifted = update(drop=.24, lift=.035, toe_shift=.06, interval_ns=33_000_000)
        self.assertEqual(lifted["support"], [False, True])
        self.assertAlmostEqual(update()["pelvis_height"], 0.)
