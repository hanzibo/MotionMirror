"""No camera, ROS, simulator RPC or robot output: shared visual pose and IK."""
import csv
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
import numpy as np
import test_sam_visual_preview as visual_fixture
from optusbproj_ubuntu.sam_pose_runtime import SamFrameUnavailable, SamObservationStale, SamPoseRuntime, selected_sample
from optusbproj_ubuntu.sam_visual_preview import JOINTS
from optusbproj_ubuntu.scene_robot_state import StaleImuInput, sides_from_transforms
from optusbproj_ubuntu.pose import PoseEngine
from optusbproj_ubuntu.x1_live import LiveRetargeter, readiness
from optusbproj_ubuntu.x1_live_recording import X1DiagnosticRecorder

URDF = Path(__file__).resolve().parents[2]/'urdf-model/pkg_robot_model/urdf/pkg_robot_model.urdf'


def prepared():
    e=visual_fixture.VisualTests().sample()
    e.captured_mono_ns=time.monotonic_ns()
    e.diagnostics['vision_epoch']='test-session'
    r=SamPoseRuntime();r.bind(e);r.active=set(JOINTS);r.update(e)
    return r,e


class RuntimeTests(unittest.TestCase):
    def test_visual_demo_distinguishes_capture_timeout_and_fast_invalid_frame(self):
        runtime, estimate = prepared()
        captured = estimate.captured_mono_ns
        with self.assertRaises(SamObservationStale) as stale:
            runtime.sample(['left'], [], now=captured / 1e9 + 1.038, demo_hold=True)
        self.assertAlmostEqual(stale.exception.age, 1.038)

        estimate.diagnostics['sam_single_person'] = True
        runtime.note_unavailable(runtime.epoch, captured + 1, '检测到多人')
        viewer = SimpleNamespace(motion_source='sam', sam_pose_runtime=runtime)
        with self.assertRaisesRegex(SamFrameUnavailable, '检测到多人'):
            selected_sample(viewer, ['left'], [], demo_visual_hold=True)

    def test_same_pose_contract_without_imus_and_no_timestamp_renewal(self):
        r,e=prepared()
        viewer=SimpleNamespace(motion_source='sam',replay_mode=False,sam_pose_runtime=r)
        data,sig=selected_sample(viewer,['left','right'],['left','right'])
        expected=sides_from_transforms(PoseEngine().transforms(),['left','right'],['left','right'])
        for side in expected:
            np.testing.assert_allclose(data['sides'][side]['points'],expected[side]['points'],atol=1e-10)
        self.assertEqual(data['device_ages_ms'],{})
        original=r.key;r.update(e);self.assertEqual(original,r.key)
        with self.assertRaises(StaleImuInput):r.sample(['left'],[],now=e.captured_mono_ns/1e9+.251)
        r.reset();r.update(e)
        self.assertNotEqual(sig,r.sample(['left'],[])[1])
        viewer.replay_mode=True
        with self.assertRaises(ValueError):selected_sample(viewer,['left'],[])

    def test_invalid_session_groups_and_context_are_rejected(self):
        r,e=prepared();r.active.remove('right_forearm')
        with self.assertRaises(ValueError):r.sample(['right'],[])
        r.active.add('right_forearm');r.context_check=lambda **_: '视觉已暂停'
        with self.assertRaisesRegex(ValueError,'暂停'):r.sample(['left'],[])
        r.context_check=None;e.diagnostics['vision_epoch']='changed';r.update(e)
        with self.assertRaisesRegex(ValueError,'会话变化'):r.sample(['left'],[])
        r.invalidate('重新参考')
        self.assertIsNone(r.ref)

    def test_x1_two_backends_optional_palms_and_diagnostic_recording(self):
        for backend in ('least_squares','jacobian'):
            for hands in (False,True):
                r,e=prepared();engine=PoseEngine()
                e.diagnostics['sam_runtime']={'run_id':'test-sam-run','frame_status':{'captured':True}}
                self.assertEqual(readiness(engine,pose_runtime=r),[])
                worker=LiveRetargeter(engine,URDF,pose_runtime=r,backend=backend,
                    follow_left_hand=hands,follow_right_hand=hands)
                angles,status=worker.step(now=e.captured_mono_ns/1e9)
                self.assertEqual(len(angles),12);self.assertTrue(np.isfinite(angles).all())
                self.assertEqual(worker.ids,{})
                with tempfile.TemporaryDirectory() as folder:
                    rec=X1DiagnosticRecorder(Path(folder),worker,URDF)
                    rec.write_frame(worker,angles,status,tick_mono_ns=e.captured_mono_ns,
                                    send_seq=1,ack_seq=None,ack_recv_mono_ns=None,ros_subscribers=0)
                    rec.close()
                    manifest=json.loads((rec.path/'manifest.json').read_text())
                    self.assertEqual(manifest['source_kind'],'sam')
                    self.assertTrue(manifest['sam_runtime_runs']['test-sam-run']['frame_status']['captured'])
                    with (rec.path/'frames.csv').open() as stream:
                        rows=list(csv.DictReader(stream))
                    self.assertEqual(rows[0]['source_frame_ns'],str(e.captured_mono_ns))
                r.reset()
                with self.assertRaises(ValueError):worker.step()

    def test_coppelia_solver_accepts_identical_visual_snapshot(self):
        from test_scene_robot import fixture
        from optusbproj_ubuntu.scene_robot_model import SceneArm
        from optusbproj_ubuntu.scene_robot_solver import SceneSolver
        r,e=prepared();data,_=r.sample(['left'],['left'])
        model=SceneArm(fixture(),np.full(6,-3.),np.full(6,3.))
        solver=SceneSolver({'left':model},np.eye(3),PoseEngine().transforms())
        result=solver.solve(data,{'left':np.zeros(6)},120,240,.05)
        self.assertTrue(np.isfinite(result.targets['left']).all())

    def test_x1_visual_full_pose_and_stale_input(self):
        from scipy.spatial.transform import Rotation
        from optusbproj_ubuntu.sam_visual_preview import F
        r,e=prepared()
        worker=LiveRetargeter(PoseEngine(),URDF,pose_runtime=r,backend='jacobian',
            task_mode='pose',follow_left_hand=True,follow_right_hand=True)
        c=r.ref[1]
        rotation=Rotation.from_euler('y',20,degrees=True).as_matrix()
        for j in (75,76,78):
            e.diagnostics['raw_mhr127_rotations'][j]=(F.T@c.T@rotation@c@F).tolist()
        e.captured_mono_ns+=1_000_000;r.update(e)
        angles,status=worker.step(now=e.captured_mono_ns/1e9)
        self.assertTrue(np.isfinite(angles).all())
        np.testing.assert_allclose(status['left']['target_pose'][:3,:3],
                                   rotation@worker.robot_hand_zero['left'],atol=1e-10)
        with self.assertRaises(StaleImuInput):worker.step(now=e.captured_mono_ns/1e9+.351)


class SourceGuiTests(unittest.TestCase):
    def test_main_pose_source_switch_stops_simulations_and_preserves_imu(self):
        from PySide6 import QtWidgets
        from unittest.mock import Mock, patch
        from optusbproj_ubuntu.fusion_gui import FusionWindow
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        class Source:
            def seen_devices(self,max_age=3):return {}
            def close(self):pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow,'start_camera'):
            w=FusionWindow(Source(),Path(folder)/'settings.json',{}, {},camera_source='orbbec')
            w.poll_timer.stop();w.stats_timer.stop()
            try:
                r,e=prepared();e.diagnostics['vision_epoch']=w.vision_epoch
                w.sam_pose_runtime.bind(e);w.sam_pose_runtime.active=set(JOINTS);w.sam_pose_runtime.update(e)
                scene=Mock();x1=Mock()
                w.scene_robot_dialog=scene;w.x1_preview_dialog=x1
                w.motion_source_combo.setCurrentIndex(1)
                scene.halt.assert_called_once();x1.stop.assert_called_once()
                self.assertEqual(w.motion_source,'sam')
                w._render_pose()
                for actor,matrix in zip(w.actors,w.sam_pose_runtime.matrices):
                    np.testing.assert_allclose(actor.user_matrix,matrix)
                self.assertFalse(w.live_compare_checkbox.isEnabled())
                # No visual observation while paused, even with a fresh cached frame.
                with self.assertRaisesRegex(ValueError,'暂停'):selected_sample(w,['left'],[])
                w.motion_source_combo.setCurrentIndex(0)
                self.assertEqual(w.motion_source,'imu');self.assertTrue(w.live_compare_checkbox.isEnabled())
                self.assertFalse(w.engine.current)
            finally:
                w.scene_robot_dialog=None;w.x1_preview_dialog=None;w.close()
