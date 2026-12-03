"""CPU contracts for SAM semantics, replay and heading-only correction."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.sam3d_observation import observation_from_pose
from optusbproj_ubuntu.rgbd_pose import RGBDPoseEstimate
from optusbproj_ubuntu.rgbd_fusion import visual_direction,HeadingCorrector

class SAMContracts(unittest.TestCase):
    def make(self,shift=0):
        points=np.arange(210,dtype=float).reshape(70,3)/100
        pose=dict(pred_global_rots=np.tile(np.eye(3),(127,1,1)),pred_keypoints_3d=points+shift,pred_joint_coords=np.zeros((127,3)),pred_keypoints_2d=np.zeros((70,2)))
        return observation_from_pose(pose,SimpleNamespace(captured_mono_ns=123,frame_rgb=None),dict(config={}),10,'epoch')

    def test_reference_not_depth_and_roundtrip(self):
        estimate=self.make();row=estimate.to_record()
        self.assertEqual(row['format'],'sam3d-bone-observation-v1')
        self.assertEqual(row['support'],[0.]*8)
        restored=RGBDPoseEstimate.from_record(row)
        np.testing.assert_allclose(restored.points_camera_m,estimate.points_camera_m)
        self.assertEqual(restored.captured_mono_ns,123)

    def test_wrist_semantics_and_translation_invariance(self):
        a=self.make();b=self.make(10)
        np.testing.assert_allclose(a.points_camera_m[4],[1.86,1.87,1.88])
        for part in ('left_upper_arm','right_forearm'):
            da,_=visual_direction(a.to_record(),part)
            db,_=visual_direction(b.to_record(),part)
            np.testing.assert_allclose(da,db)

    def test_large_heading_direct_reference_keeps_rate_and_gravity(self):
        target=Rotation.from_euler('z',70,degrees=True).apply([1,0,0])
        standard=HeadingCorrector([0,0,1]);self.assertFalse(standard.update(1,[1,0,0],target)[0])
        direct=HeadingCorrector([0,0,1]);self.assertTrue(direct.update(1,[1,0,0],target,direct_reference=True)[0])
        self.assertLessEqual(abs(np.degrees(direct.offset_rad)),.300001)
        np.testing.assert_allclose(direct.rotation()@[0,0,1],[0,0,1])
        self.assertFalse(direct.update(2,[0,0,1],[0,0,1],direct_reference=True)[0])

    def test_observation_always_uses_raw_points(self):
        points = np.arange(210, dtype=float).reshape(70, 3)/100
        pose = dict(pred_global_rots=np.tile(np.eye(3), (127, 1, 1)),
                    pred_keypoints_3d=points, pred_joint_coords=np.zeros((127, 3)),
                    pred_keypoints_2d=np.zeros((70, 2)), mhr_keypoints_3d_one_euro=points+1)
        frame = SimpleNamespace(captured_mono_ns=123, frame_rgb=None)
        estimate = observation_from_pose(pose, frame, dict(config={'one_euro_enabled': True}), 1, 'e')
        np.testing.assert_allclose(estimate.points_camera_m, self.make().points_camera_m)

class LaunchEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])

    def test_standard_restricts_size_and_acceleration(self):
        from optusbproj_ubuntu.sam3d_dialog import SAM3DDialog
        dialog=SAM3DDialog()
        dialog.fields['backend'].setCurrentIndex(1)
        config=dialog.config()
        self.assertEqual(config['image_size'],512)
        self.assertFalse(config['trt_backbone'])
        self.assertFalse(config['decoder_compile'])
        self.assertFalse(dialog.fields['image_size'].isEnabled())
        dialog.close()

    def test_full_mode_requires_512(self):
        from optusbproj_ubuntu.sam3d_dialog import SAM3DDialog
        dialog=SAM3DDialog()
        dialog.fields['mode'].setCurrentIndex(1)
        self.assertEqual(dialog.config()['image_size'],512)
        dialog.close()
