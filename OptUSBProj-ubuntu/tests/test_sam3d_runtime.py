"""Watchdog, failure evidence, and isolated display transport regressions."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6 import QtCore
from test_camera_calibration_gui import Owner
from optusbproj_ubuntu.camera_calibration_gui import CameraCalibrationDialog
from optusbproj_ubuntu.fusion_recording import FusionSessionRecorder
from optusbproj_ubuntu.sam3d_mesh_preview import MeshPreviewClient


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_hidden_display_cache_does_not_abort_before_three_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = Owner(Path(folder)/'record', [100.])
            dialog = CameraCalibrationDialog(owner)
            dialog.devices = dict(owner.engine.assignments)
            dialog.reference_epochs = {d:None for d in dialog.devices.values()}
            dialog.capture_camera_epoch = dialog.capture_vision_epoch = None
            owner._last_pose_observation_ns = 100_000_000_000
            owner.last_pose_estimate = None
            # Keep camera live while the inference result is temporarily absent.
            with patch('optusbproj_ubuntu.camera_calibration_gui.time.monotonic_ns',return_value=102_000_000_000):
                owner.last_rgbd_observation.captured_mono_ns = 102_000_000_000
                self.assertIsNone(dialog.monitor_error())
            with patch('optusbproj_ubuntu.camera_calibration_gui.time.monotonic_ns',return_value=103_100_000_000):
                owner.last_rgbd_observation.captured_mono_ns = 103_100_000_000
                self.assertIn('3秒', dialog.monitor_error())
                owner.rgbd_pose_enabled.setChecked(False)
                self.assertIn('已关闭', dialog.monitor_error())
            dialog.close();owner.close()

    def test_abort_in_countdown_saves_evidence_without_recording(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder):
            owner = Owner(Path(folder)/'record', [100.])
            dialog = CameraCalibrationDialog(owner)
            with patch('optusbproj_ubuntu.camera_calibration_gui.time.monotonic_ns',return_value=100_000_000_000):
                dialog.begin();dialog.timer.stop()
                owner.live = False
                dialog.tick()
            self.assertEqual(owner.starts, 0)
            data = json.loads(Path(dialog.diagnostic_path).read_text())
            self.assertIn('超过2秒', data['reason'])
            self.assertIsNone(data['recording'])
            self.assertIn('calibration_heartbeat', [r['event'] for r in data['events']])
            self.assertIsNone(owner._calibration_trace)
            dialog.close();owner.close()

    def test_disk_failure_still_closes_streams_and_recorder_thread(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = FusionSessionRecorder(Path(folder))
            with patch.object(recorder,'_flush_ready',side_effect=OSError(28,'No space left')):
                with self.assertRaises(OSError):recorder.close()
            self.assertFalse(recorder._worker.is_alive())
            self.assertTrue(recorder.imu_file.closed)
            self.assertTrue(recorder.runtime_file.closed)
            self.assertIn('No space',json.loads((recorder.path/'manifest.json').read_text())['error'])

    def test_unresponsive_display_cannot_block_submit_or_shutdown(self):
        # Real child process, deliberately never reads commands. Parent publishes
        # repeatedly without waiting for the child, then terminates it promptly.
        import subprocess
        real_popen = subprocess.Popen
        def stalled(*args, **kwargs):
            import sys
            return real_popen([sys.executable,'-c','import time; time.sleep(20)'],**kwargs)
        import numpy as np
        snapshot = dict(rgb=np.zeros((16,16,3),np.uint8), vertices=np.ones((3,3),np.float32),
                        faces=np.array([[0,1,2]],np.uint32), k=np.eye(3),captured_mono_ns=time.monotonic_ns())
        with patch('optusbproj_ubuntu.sam3d_mesh_preview.subprocess.Popen',side_effect=stalled):
            client = MeshPreviewClient()
            client.start()
            start = time.monotonic()
            for _ in range(1000):client.submit(snapshot)
            self.assertLess(time.monotonic()-start, .5)
            self.assertGreater(client.skipped, 0)
            QtCore.QThread.msleep(100)
            client.stop()
            self.assertTrue(client.wait(2000))
            self.assertIsNone(client.process)


if __name__ == '__main__':unittest.main()
