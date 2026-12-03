"""The shared stream uses capture time and preserves raw recording channels."""
import json
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from optusbproj_ubuntu.sam_visual_preview import JOINTS, rotations
from optusbproj_ubuntu.visual_pose_filter import DEFAULTS, VisualGate, VisualPoseFilter, gated_pose
import test_sam3d_observation as fixtures


class VisualPoseFilterTests(unittest.TestCase):
    def frame(self, stamp, angle, *, model='fab', target='first'):
        estimate = fixtures.SAMContracts().make()
        estimate.captured_mono_ns = stamp
        d = estimate.diagnostics
        d.update(observation_source=model, target_id=target, pred_cam_t=[angle, 0., 3.])
        d['raw_mhr127_rotations'][JOINTS['pelvis']] = Rotation.from_rotvec([angle, 0., 0.]).as_matrix().tolist()
        return estimate

    def test_shared_output_is_causal_and_serializable(self):
        stage = VisualPoseFilter({'translation': (True, 1.5, 5., 1.)})
        first = self.frame(1_000_000_000, 0.)
        second = self.frame(1_100_000_000, .4)
        for frame in (first, second):
            stage.apply(frame, frame.captured_mono_ns)
        d = second.diagnostics
        saved = d['visual_pose_filter']
        root_x = saved['pelvis_camera_m'][0]
        self.assertTrue(0 < root_x < .4)
        self.assertEqual(d['pred_cam_t'], [.4, 0., 3.])
        raw, smoothed = rotations(second, filtered=False), rotations(second)
        self.assertTrue(0 < np.linalg.norm(raw-smoothed) < np.linalg.norm(raw-rotations(first)))
        replay = type(second).from_record(second.to_record())
        np.testing.assert_array_equal(rotations(replay), smoothed)
        stage.apply(replay, second.captured_mono_ns+100_000_000)
        self.assertIs(replay.diagnostics['visual_pose_filter'], saved)

    def test_resets_after_source_change_person_change_gap_or_invalid_frame(self):
        for first, second in (
            (self.frame(0, 0., model='sam3d'), self.frame(100_000_000, .4)),
            (self.frame(0, 0.), self.frame(100_000_000, .4, target='second')),
            (self.frame(0, 0.), self.frame(600_000_000, .4)),
        ):
            stage = VisualPoseFilter()
            stage.apply(first, first.captured_mono_ns)
            stage.apply(second, second.captured_mono_ns)
            np.testing.assert_array_equal(rotations(second), rotations(second, filtered=False))
            self.assertNotIn('pelvis_camera_m', second.diagnostics['visual_pose_filter'])
        stage = VisualPoseFilter()
        stage.apply(first, first.captured_mono_ns)
        stage.apply(self.frame(100_000_000, .8), 700_000_000)
        recovered = self.frame(200_000_000, .4)
        stage.apply(recovered, recovered.captured_mono_ns)
        np.testing.assert_array_equal(rotations(recovered), rotations(recovered, filtered=False))

    def test_enabling_translation_preserves_rotation_history(self):
        stage = VisualPoseFilter()
        first, second = self.frame(0, 0.), self.frame(100_000_000, .4)
        stage.apply(first, 0)
        stage.configure(dict(DEFAULTS, translation=(True, 1.5, 5., 1.)))
        stage.apply(second, second.captured_mono_ns)
        self.assertGreater(np.linalg.norm(rotations(second)-rotations(second, filtered=False)), 0)
        np.testing.assert_allclose(second.diagnostics['visual_pose_filter']['pelvis_camera_m'], [.4, 0., 3.])

    def test_gate_preserves_raw_recording_and_supplies_a_coherent_camera_pose(self):
        estimate = self.frame(1_000_000_000, 0.)
        pose = dict(pred_joint_coords=np.zeros((127, 3)),
                    pred_global_rots=np.broadcast_to(np.eye(3), (127, 3, 3)),
                    pred_cam_t=np.array([0., 0., 3.]),
                    pred_keypoints_3d=np.ones((70, 3)),
                    pred_keypoints_2d=np.zeros((70, 2)))
        rotations_cv = np.broadcast_to(np.diag([1., -1., -1.]), (127, 3, 3))
        bones = Mock()
        bones.last_gates = np.array([.4])
        bones.step.return_value = (np.zeros((127, 3)), rotations_cv, np.array([.2, 0., 3.]))
        landmarks = Mock()
        landmarks.step.return_value = (np.full((70, 3), .5), None)
        gate = VisualGate(None)
        gate.filters = bones, landmarks
        raw = estimate.to_record()
        gate.apply(estimate, pose, np.zeros((50, 50, 3), np.uint8), ('epoch-a',), [1, 1, 20, 20])

        replay = type(estimate).from_record(json.loads(json.dumps(estimate.to_record())))
        result = gated_pose(replay)
        np.testing.assert_array_equal(rotations(replay), rotations_cv)
        self.assertEqual(result['camera_translation_m'], [.2, 0., 3.])
        self.assertEqual(result['pelvis_camera_m'], result['camera_translation_m'])
        self.assertEqual(result['landmarks_local_m'][15], [.5, .5, .5])
        self.assertEqual(estimate.diagnostics['pred_cam_t'], [0., 0., 3.])
        self.assertEqual(raw['points_camera_m'], replay.to_record()['points_camera_m'])
        bones.reset.reset_mock()
        gate.apply(estimate, pose, np.zeros((50, 50, 3), np.uint8), ('epoch-a',), [25, 25, 49, 49])
        bones.reset.assert_called_once()

    def test_gate_and_raw_modes_bypass_one_euro(self):
        stage = VisualPoseFilter()
        estimate = self.frame(1_000_000_000, .4)
        for mode in ('raw', 'visual_gate'):
            previous = stage.selection
            stage.configure(dict(DEFAULTS, mode=mode))
            self.assertNotEqual(stage.selection, previous)
            stage.apply(estimate, estimate.captured_mono_ns)
            self.assertNotIn('visual_pose_filter', estimate.diagnostics)
