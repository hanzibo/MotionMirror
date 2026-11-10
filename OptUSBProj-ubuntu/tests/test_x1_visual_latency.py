"""Latest-only GUI notification and bounded X1 vision gaps, without model/ROS."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from PySide6 import QtCore, QtWidgets
from optusbproj_ubuntu.sam3d_worker import SAM3DWorker
from optusbproj_ubuntu.x1_live_gui import X1PreviewDialog
from optusbproj_ubuntu.scene_robot_state import StaleImuInput
from test_sam_pose_runtime import prepared
from optusbproj_ubuntu.x1_live import LiveRetargeter
from optusbproj_ubuntu.pose import PoseEngine
from test_x1_live import URDF


class LatencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_result_signal_is_latest_only_and_delivered_on_gui_thread(self):
        worker=SAM3DWorker(settings={},vision_epoch='a')
        class Receiver(QtCore.QObject):
            def __init__(self):
                super().__init__();self.values=[];self.threads=[]
            @QtCore.Slot()
            def ready(self):
                self.values.append(worker.take_latest())
                self.threads.append(QtCore.QThread.currentThread())
        receiver=Receiver();worker.result_ready.connect(receiver.ready)
        class Producer(QtCore.QThread):
            def run(self):
                worker.publish_result(1,'a');worker.publish_result(2,'a')
                worker.publish_result(3,'old')
        thread=Producer();thread.start();thread.wait()
        for _ in range(10):
            self.app.processEvents();QtCore.QThread.msleep(1)
        self.assertEqual(receiver.values,[2]);self.assertEqual(worker.result_skipped,1)
        self.assertIs(receiver.threads[0],self.app.thread())
        worker.stop();self.assertFalse(worker.publish_result(4,'a'))

    def dialog(self, stage, age):
        runtime=NS(estimate=NS(captured_mono_ns=10,diagnostics={'sam_transport':{'inference_ms':100}}))
        retargeter=Mock(pose_runtime=runtime,max_age_s=.35,hands={})
        failure=StaleImuInput('SAM','图像',age,source='视觉',max_age_s=.35)
        if stage=='before_ik':retargeter.step.side_effect=failure
        else:
            retargeter.step.return_value=(tuple([0.]*12),{})
            runtime.sample=Mock(side_effect=failure)
        return NS(host=NS(motion_source='sam',calibration_dialog=None,settings_dialog=None),
            retargeter=retargeter,sender=Mock(),_poll_gripper_status=Mock(),
            _collision_ready=lambda:True,collision_protection=Mock(isChecked=lambda:False),
            recorder=Mock(),ros_status=Mock(),stop=Mock())

    def test_gap_holds_without_send_or_commit_then_times_out(self):
        for stage in ('before_ik','after_ik'):
            d=self.dialog(stage,.4)
            X1PreviewDialog._tick(d)
            d.stop.assert_not_called();d.sender.send.assert_not_called()
            d.retargeter.accept_published.assert_not_called()
            self.assertTrue(d._vision_waiting)
            self.assertEqual(d.recorder.event.call_args.args[0],'vision_input_waiting')
            self.assertEqual(d.recorder.event.call_args.kwargs['stage'],stage)
            d=self.dialog(stage,1.01);X1PreviewDialog._tick(d)
            d.stop.assert_called_once();d.sender.send.assert_not_called()
            self.assertEqual(d.recorder.event.call_args.args[0],'vision_input_timeout')

    def test_fresh_frame_recovery_preserves_signature_and_joint_step(self):
        runtime,e=prepared()
        worker=LiveRetargeter(PoseEngine(),URDF,pose_runtime=runtime)
        q,_=worker.step(now=e.captured_mono_ns/1e9+.3)
        with self.assertRaises(StaleImuInput):worker.step(now=e.captured_mono_ns/1e9+.4)
        e.captured_mono_ns+=500_000_000;runtime.update(e)
        next_q,_=worker.step(now=e.captured_mono_ns/1e9)
        import numpy as np
        self.assertLessEqual(max(abs(np.asarray(next_q)-q)),np.deg2rad(9)+1e-9)

    def test_diagnostics_events_survive_zero_frame_session(self):
        from optusbproj_ubuntu.x1_live_recording import X1DiagnosticRecorder
        r,e=prepared();worker=LiveRetargeter(PoseEngine(),URDF,pose_runtime=r)
        with tempfile.TemporaryDirectory() as folder:
            rec=X1DiagnosticRecorder(Path(folder),worker,URDF)
            rec.event('vision_input_waiting',stage='before_ik',age_ms=400)
            rec.close('test timeout')
            events=[json.loads(line) for line in (rec.path/'events.jsonl').read_text().splitlines()]
            self.assertEqual(events[0]['stage'],'before_ik')
            self.assertEqual(json.loads((rec.path/'manifest.json').read_text())['frames'],0)
