import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.sam_visual_preview import reference,transforms,F
from optusbproj_ubuntu.rgbd_fusion import HeadingCorrector
from optusbproj_ubuntu.skeleton import PARTS

class VisualTests(unittest.TestCase):
    def sample(self):
        p=np.zeros((70,3));p[5]=[-1,0,0];p[6]=[1,0,0];p[9]=[-1,1,0];p[10]=[1,1,0]
        return SimpleNamespace(diagnostics=dict(raw_mhr70=p.tolist(),raw_mhr127_rotations=np.tile(np.eye(3),(127,1,1)).tolist()))
    def test_reference_neutral_fixed_lengths_and_full_twist(self):
        e=self.sample();ref=reference(e);base=transforms(e,ref)
        for m in base:np.testing.assert_allclose(m[:3,:3],np.eye(3),atol=1e-10)
        # Model z-axis twist keeps the long axis fixed but rotates full orientation.
        c=ref[1];a=Rotation.from_euler('z',70,degrees=True).as_matrix()
        r=F.T@c.T@a@c@F
        e.diagnostics['raw_mhr127_rotations'][76]=r.tolist()
        result=transforms(e,ref)
        np.testing.assert_allclose(result[4][:3,:3],a,atol=1e-9)
        for i,p in enumerate(PARTS):
            if p.parent is not None:self.assertAlmostEqual(np.linalg.norm(result[i][:3,3]-result[p.parent][:3,3]),np.linalg.norm(p.offset))
    def test_invalid_rotation(self):
        e=self.sample();e.diagnostics['raw_mhr127_rotations'][75]=np.zeros((3,3)).tolist()
        with self.assertRaises(ValueError):reference(e)
    def test_zero_tau_still_respects_speed(self):
        c=HeadingCorrector([0,0,1],tau_s=0,max_rate_deg_s=10)
        c.update(1,[1,0,0],[0,1,0],direct_reference=True)
        self.assertAlmostEqual(np.degrees(c.offset_rad),1)
        for tau,rate in [(-1,3),(float('nan'),3),(1,0)]:
            with self.assertRaises(ValueError):HeadingCorrector([0,0,1],tau_s=tau,max_rate_deg_s=rate)

    def test_online_dynamics_preserves_offsets(self):
        from optusbproj_ubuntu.live_rgbd_fusion import LiveRGBDFusion
        f=LiveRGBDFusion(None);c=HeadingCorrector([0,0,1]);c.offset_rad=.4
        f.bindings={'arm':({},c)}
        f.set_dynamics(.2,80)
        self.assertEqual(c.offset_rad,.4)
        self.assertEqual(c.tau_s,.2)
        self.assertAlmostEqual(np.degrees(c.max_rate),80)
        with self.assertRaises(ValueError):f.set_dynamics(-1,20)
        self.assertEqual(c.tau_s,.2)

    def test_countdown_waits_for_post_deadline_frame(self):
        from unittest.mock import Mock,patch
        from optusbproj_ubuntu.sam_visual_preview import Preview
        e=SimpleNamespace(captured_mono_ns=900,diagnostics={'vision_epoch':'a'})
        o=SimpleNamespace(last_pose_estimate=e,replay_mode=False)
        host=SimpleNamespace(capture_deadline=1000,capture_epoch='a',owner=o,status=Mock(),cancel_capture=Mock(),capture=Mock())
        with patch('optusbproj_ubuntu.sam_visual_preview.time.monotonic_ns',return_value=1100):
            Preview.check_age(host)
            host.capture.assert_not_called()
            e.captured_mono_ns=1050
            Preview.check_age(host)
            host.cancel_capture.assert_called_once();host.capture.assert_called_once()
        host.capture.reset_mock();host.cancel_capture.reset_mock();e.captured_mono_ns=900
        with patch('optusbproj_ubuntu.sam_visual_preview.time.monotonic_ns',return_value=4_000_001_000):
            Preview.check_age(host)
            host.capture.assert_not_called();host.cancel_capture.assert_called_once()

    def test_full_body_rotation_has_no_double_parent_rotation(self):
        from optusbproj_ubuntu.sam_visual_preview import JOINTS
        e=self.sample();ref=reference(e);neutral=transforms(e,ref)
        a=Rotation.from_euler('zyx',[35,10,-5],degrees=True).as_matrix();c=ref[1]
        raw=F.T@c.T@a@c@F
        for j in JOINTS.values():e.diagnostics['raw_mhr127_rotations'][j]=raw.tolist()
        out=transforms(e,ref)
        self.assertEqual(len(JOINTS),15)
        for before,after in zip(neutral,out):
            np.testing.assert_allclose(after[:3,:3],a,atol=1e-10)
            np.testing.assert_allclose(after[:3,3],a@before[:3,3],atol=1e-10)
        np.testing.assert_array_equal(out[0][:3,3],np.zeros(3))

    def test_disabled_parts_inherit_parent_and_legs_are_independent(self):
        e=self.sample();ref=reference(e);c=ref[1]
        a=Rotation.from_euler('y',40,degrees=True).as_matrix()
        raw=F.T@c.T@a@c@F
        e.diagnostics['raw_mhr127_rotations'][1]=raw.tolist()
        out=transforms(e,ref,enabled_parts={'pelvis'})
        for part in out:np.testing.assert_allclose(part[:3,:3],a,atol=1e-10)
        e=self.sample();ref=reference(e);e.diagnostics['raw_mhr127_rotations'][2]=raw.tolist()
        out=transforms(e,ref)
        np.testing.assert_allclose(out[9][:3,:3],a,atol=1e-10)
        np.testing.assert_allclose(out[12][:3,:3],np.eye(3),atol=1e-10)
        for i,p in enumerate(PARTS):
            if p.parent is not None:self.assertAlmostEqual(np.linalg.norm(out[i][:3,3]-out[p.parent][:3,3]),np.linalg.norm(p.offset))

    def test_head_relative_to_torso_and_empty_filtered_selection(self):
        from optusbproj_ubuntu.rotation_one_euro import RotationOneEuro
        e=self.sample();e.captured_mono_ns=100;ref=reference(e);c=ref[1]
        a=Rotation.from_euler('z',25,degrees=True).as_matrix()
        e.diagnostics['raw_mhr127_rotations'][113]=(F.T@c.T@a@c@F).tolist()
        out=transforms(e,ref)
        np.testing.assert_allclose(out[1][:3,:3],np.eye(3))
        np.testing.assert_allclose(out[2][:3,:3],a,atol=1e-10)
        out=transforms(e,ref,RotationOneEuro(),enabled_parts=set())
        for m in out:np.testing.assert_allclose(m[:3,:3],np.eye(3),atol=1e-10)
