from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent))

from PySide6 import QtWidgets, QtGui

from optusbproj_ubuntu.fusion_capture import CameraObservation
from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.fusion_recording import FusionSessionRecorder
from optusbproj_ubuntu.fusion_replay import FusionSessionReplay


class FusionGuiTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_instanthmr_requires_roarm_opt_in_and_rejects_invalid_input(self):
        from test_sam_pose_runtime import prepared
        from optusbproj_ubuntu.sam_pose_runtime import SamFrameUnavailable, SamObservationStale

        source = SimpleNamespace(seen_devices=lambda max_age=3: {}, close=lambda: None)
        with TemporaryDirectory() as directory, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(source, Path(directory)/'settings.json', {}, {}, camera_source='orbbec')
            window.poll_timer.stop()
            try:
                _, estimate = prepared()
                visual = window.sam_pose_runtime
                window.vision_metadata = {'backend': 'instanthmr'}
                window.vision_epoch = 'instant-test'
                window.motion_source = 'sam'
                with patch.object(window.rgbd_pose_enabled, 'isChecked', return_value=True):
                    estimate.diagnostics.update(observation_source='instanthmr', vision_epoch=window.vision_epoch)
                    visual.active.update(('right_upper_arm', 'right_forearm'))
                    visual.bind(estimate)
                    visual.update(estimate)
                    now = estimate.captured_mono_ns / 1e9
                    with self.assertRaisesRegex(ValueError, '不支持 InstantHMR'):
                        visual.sample(('right',), (), now=now)
                    sample, _ = visual.sample(('right',), (), now=now, allow_instanthmr=True)
                    self.assertEqual(set(sample['sides']), {'right'})
                    with self.assertRaises(SamObservationStale):
                        visual.sample(('right',), (), now=now + .251, allow_instanthmr=True)
                    visual.note_unavailable(visual.epoch, estimate.captured_mono_ns + 1, '未检测到人体')
                    with self.assertRaisesRegex(SamFrameUnavailable, '未检测到人体'):
                        visual.sample(('right',), (), now=now, allow_instanthmr=True)
                    window.vision_epoch = 'new-session'
                    with self.assertRaisesRegex(ValueError, '重新采集参考'):
                        visual.sample(('right',), (), now=now, allow_instanthmr=True)
            finally:
                window.close()

    def test_calibrated_webcam_uses_sam_only_and_invalidates_reference_on_switch(self):
        class Source:
            def seen_devices(self, max_age=3):return {}
            def close(self):pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, 'start_camera'):
            w=FusionWindow(Source(), Path(directory)/'settings.json', {}, {}, camera_source='calibrated_webcam')
            w.poll_timer.stop()
            try:
                self.assertEqual(w.camera_source_combo.currentData(),'calibrated_webcam')
                self.assertEqual(w.camera_capture_mode.currentData(),'rgb')
                self.assertFalse(w.camera_capture_mode.isEnabled())
                self.assertFalse(w.depth_preview.isEnabled())
                with patch.object(w._camera_controller,'pose_factory') as factory:
                    w.rgbd_pose_enabled.setChecked(True)
                    factory.assert_not_called()
                self.assertFalse(w.rgbd_pose_enabled.isChecked())
                w.sam_source.setChecked(True)
                w.pose_worker=Mock()
                w.rgbd_pose_enabled.setChecked(True)
                self.assertTrue(w.rgbd_pose_enabled.isChecked())
                w.rgbd_pose_enabled.setChecked(False)
                w.pose_worker.stop.assert_not_called()
                w.sam_pose_runtime.ref=object()
                epoch=w.vision_epoch
                w.camera_source_combo.setCurrentIndex(w.camera_source_combo.findData('orbbec'))
                self.assertIsNone(w.sam_pose_runtime.ref)
                self.assertNotEqual(epoch,w.vision_epoch)
                w.pose_worker.select_target.assert_called_once_with(None,'auto',w.vision_epoch)
                self.assertTrue(w.camera_capture_mode.isEnabled())
            finally:
                w.pose_worker=None
                w.close()

    def test_sam_observation_toggle_keeps_model_until_explicit_release(self):
        class FakeSource:
            def seen_devices(self, max_age=3):return {}
            def close(self):pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(FakeSource(), Path(directory)/'settings.json', {}, {}, camera_source='orbbec')
            window.poll_timer.stop()
            worker = Mock()
            try:
                window.sam_source.setChecked(True)
                window.pose_worker = worker
                with patch.object(window._camera_controller, 'pose_factory') as factory:
                    window.rgbd_pose_enabled.setChecked(True)
                    window.last_pose_estimate = object()
                    window.rgbd_pose_enabled.setChecked(False)
                    worker.stop.assert_not_called()
                    self.assertIsNone(window.last_pose_estimate)
                    self.assertIn('SAM 模型保留', window.pose_status.text())
                    window.rgbd_pose_enabled.setChecked(True)
                    self.assertIs(window.pose_worker, worker)
                    factory.assert_not_called()
                    button = next(b for b in window.findChildren(QtWidgets.QPushButton)
                                  if b.text() == '释放视觉模型')
                    button.click()
                    worker.stop.assert_called_once()
                    self.assertFalse(window.rgbd_pose_enabled.isChecked())
            finally:
                window.pose_worker = None
                window.close()

    def test_rgb_only_selector_disables_depth_preview_and_rejects_depth_backend(self):
        class Source:
            def seen_devices(self, max_age=3):return {}
            def close(self):pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(Source(), Path(directory)/'settings.json', {}, {}, camera_source='orbbec')
            window.poll_timer.stop()
            try:
                window.depth_preview.setChecked(True)
                window.camera_capture_mode.setCurrentIndex(window.camera_capture_mode.findData('rgb'))
                self.assertFalse(window.depth_preview.isChecked())
                self.assertFalse(window.depth_preview.isEnabled())
                with patch.object(window._camera_controller, 'pose_factory') as factory:
                    window.rgbd_pose_enabled.setChecked(True)
                    factory.assert_not_called()
                self.assertFalse(window.rgbd_pose_enabled.isChecked())
                self.assertIn('仅 RGB', window.pose_status.text())
                window.camera_capture_mode.setCurrentIndex(window.camera_capture_mode.findData('rgbd'))
                self.assertTrue(window.depth_preview.isEnabled())
            finally:
                window.close()

    def test_tabs_preserve_backend_state_and_control_ownership(self):
        class Source:
            def seen_devices(self, max_age=3): return {}
            def close(self): pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(Source(), Path(directory)/'settings.json', {}, {})
            window.poll_timer.stop()
            try:
                engine, source = window.engine, window.source
                worker = Mock()
                window.pose_worker = worker
                for index in range(6):
                    window.workspace_tabs.setCurrentIndex(index)
                    self.app.processEvents()
                    self.assertIs(window.engine, engine)
                    self.assertIs(window.source, source)
                    self.assertIs(window.pose_worker, worker)
                worker.stop.assert_not_called()
                for widget, page in ((window.camera_preview, '视觉观测'),
                                     (window.session_button, '录制诊断'),
                                     (window.real_robot_button, '机器人'),
                                     (window.freeze_fusion, '动捕预览'),
                                     (window.calibration_button, '标定管理')):
                    self.assertTrue(window.workspace_pages[page].isAncestorOf(widget))
            finally:
                window.pose_worker = None
                window.close()

    def test_gripper_popup_reuses_host_packets_and_reopens(self):
        class FakeSource:
            def seen_devices(self,max_age=3):return {}
            def close(self):pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow,'start_camera'):
            w=FusionWindow(FakeSource(),Path(directory)/'settings.json',{}, {})
            w.poll_timer.stop()
            try:
                w.gripper_gesture_button.click()
                dialog=w.gripper_gesture_dialog;dialog.timer.stop()
                packet=SimpleNamespace(device_id='TEST')
                w._feed_gripper_packet(123,packet)
                self.assertEqual(dialog.source.poll_timed(),[(123,packet)])
                dialog.close();self.assertFalse(dialog.isVisible())
                w.gripper_gesture_button.click()
                self.assertIs(w.gripper_gesture_dialog,dialog)
                self.assertTrue(dialog.isVisible())
                dialog.timer.start(20)
            finally:w.close()
            self.assertFalse(dialog.timer.isActive())

    def test_body_poll_forwards_original_receive_timestamps(self):
        from optusbproj_ubuntu.gui import BodyWindow
        from optusbproj_ubuntu.gripper_gesture_gui import DemoSource
        class Source(DemoSource):
            def seen_devices(self,max_age=3):return {}
        with TemporaryDirectory() as directory:
            source=Source();window=BodyWindow(source,Path(directory)/'settings.json')
            window.poll_timer.stop()
            try:
                window._show_gripper_gesture()
                dialog=window.gripper_gesture_dialog;dialog.timer.stop()
                rows=source.poll_timed()
                with patch.object(source,'poll_timed',return_value=rows),patch.object(window,'_render_pose'):
                    window._poll()
                self.assertEqual(dialog.source.poll_timed(),rows)
                self.assertEqual(set(window.engine.packets),{'DEMO-手背','DEMO-指段'})
            finally:window.close()

    def test_detached_camera_preview_returns_without_stopping_capture(self):
        class FakeSource:
            def seen_devices(self, max_age=3):
                return {}
            def close(self):
                pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(FakeSource(), Path(directory)/"settings.json", {}, {}, camera_source="orbbec")
            window.poll_timer.stop()
            try:
                with patch.object(window, "stop_camera") as stop, patch.object(window, "_stop_session") as stop_record:
                    image = QtGui.QImage(640, 480, QtGui.QImage.Format.Format_RGB888)
                    image.fill(QtGui.QColor("red"))
                    preview = window.camera_preview
                    window._display_image(image)
                    for _ in range(2):
                        window._toggle_camera_preview_window()
                        self.app.processEvents()
                        dialog = window.camera_preview_window
                        self.assertTrue(dialog.isVisible())
                        self.assertIs(preview.parentWidget(), dialog)
                        dialog.resize(800, 700)
                        self.app.processEvents()
                        window._display_image(image)
                        self.assertEqual(preview._original.size(), image.size())
                        self.assertAlmostEqual(preview.pixmap().width()/preview.pixmap().height(), 4/3, places=2)
                        dialog.close()
                        self.app.processEvents()
                        self.assertFalse(dialog.isVisible())
                        self.assertIsNot(preview.parentWidget(), dialog)
                        self.assertEqual(preview.height(), 120)
                        self.assertFalse(window.camera_preview_placeholder.isVisible())
                    stop.assert_not_called()
                    stop_record.assert_not_called()
            finally:
                window.close()

    def test_rgbd_ready_gate_preview_and_session_snapshot(self):
        from optusbproj_ubuntu.orbbec_worker import OrbbecWorker
        from test_rgbd_capture import observation
        class FakeSource:
            def seen_devices(self, max_age=3):
                return {}
            def close(self):
                pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(FakeSource(), Path(directory)/"settings.json", {}, {},
                                  camera_source="orbbec")
            worker = OrbbecWorker()
            recorder = Mock()
            recorder.path = Path(directory)
            recorder.imu_count = recorder.frame_count = recorder.dropped_frames = 0
            recorder.trimmed_imu_packets = recorder.trimmed_camera_frames = 0
            try:
                self.assertFalse(window._start_session())
                o = observation(time.monotonic_ns())
                # Preview metadata absent from the tiny generic recorder fixture.
                o.rgbd.timing["valid_depth_fraction"] = .9
                worker.calibration = o.rgbd.calibration
                worker._latest = o
                window.camera_worker = worker
                window.depth_preview.setChecked(True)
                window._poll_rgbd()
                self.assertIs(window.last_rgbd_observation, o)
                self.assertIn("只采集", window.camera_status.text())
                with patch("optusbproj_ubuntu.fusion_gui.FusionSessionRecorder", return_value=recorder):
                    self.assertTrue(window._start_session())
                self.assertEqual(recorder.camera_calibration, worker.calibration)
                self.assertFalse(window.camera_source_combo.isEnabled())
                window._stop_session()
                recorder.close.assert_called_once()
            finally:
                window.camera_worker = None
                window.close()

    def test_replay_opens_without_live_camera_or_udp(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            recorder = FusionSessionRecorder(path, tail_trim_seconds=0)
            recorder.write_camera(CameraObservation(
                recorder.started_mono_ns, "rtmw3d",
                np.zeros((8, 12, 3), dtype=np.uint8), None, None))
            recorder.close()
            source = FusionSessionReplay(recorder.path)
            window = FusionWindow(source, path / "settings.json", {}, {})
            try:
                self.assertTrue(window.replay_mode)
                self.assertEqual(window.workspace_tabs.count(), 6)
                self.assertEqual(window.workspace_splitter.count(), 2)
                self.assertIn('视觉观测', window.workspace_pages)
                self.assertIsNone(window.camera_worker)
                self.assertFalse(window.session_button.isEnabled())
                window._poll()
                self.assertEqual(window.camera_count, 1)
            finally:
                window.close()

    def test_rgbd_vision_diagnostics_do_not_change_imu_engine(self):
        from test_rgbd_pose import fixture
        from optusbproj_ubuntu.rgbd_pose import DepthPoseEstimator
        class FakeSource:
            def seen_devices(self, max_age=3):
                return {}
            def close(self):
                pass
        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(FakeSource(), Path(directory)/"settings.json", {}, {}, camera_source="orbbec")
            try:
                assignments = dict(window.engine.assignments)
                window._render_dirty = False
                obs, xy, scores = fixture()
                result = DepthPoseEstimator().estimate(obs, xy, scores)
                window._on_pose_estimate(result)
                window._show_pose_details()
                self.assertEqual(window.engine.assignments, assignments)
                self.assertFalse(window._render_dirty)
                self.assertIs(window.pose_dialog.canvas.estimate, result)
                self.assertIn("8/8", window.pose_status.text())
                self.assertIn("近 3 秒平均 · 推理", window.pose_status.text())
                self.assertIn(window._pose_timing_text, window.pose_dialog.status.text())

                window._pose_timing_samples.clear()
                window._update_pose_timing_display(0, 40, 80)
                window._update_pose_timing_display(100_000_000, 60, 120)
                self.assertIn("推理 40 ms · 观测年龄 80 ms", window._pose_timing_text)
                window._update_pose_timing_display(500_000_000, 80, 160)
                self.assertIn("推理 60 ms · 观测年龄 120 ms", window._pose_timing_text)
                window._update_pose_timing_display(3_100_000_000, 100, 200)
                self.assertIn("推理 90 ms · 观测年龄 180 ms", window._pose_timing_text)

                result.captured_mono_ns -= 2_000_000_000
                window.pose_worker = SimpleNamespace(take_latest=lambda: None)
                window._poll_pose()
                self.assertIsNone(window.last_pose_estimate)
                self.assertIsNone(window.pose_dialog.canvas.estimate)
            finally:
                window.pose_worker = None
                window.close()

    def test_candidate_preview_is_replay_only_and_does_not_save_mapping(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            recorder = FusionSessionRecorder(path, tail_trim_seconds=0)
            recorder.close()
            source = FusionSessionReplay(recorder.path)
            settings = path / "settings.json"
            candidate = {"part": "right_upper_arm", "device_id": "WT_TEST",
                         "basis_matrix": np.eye(3).tolist()}
            window = FusionWindow(source, settings,
                                  {"right_upper_arm": "WT_TEST"}, {},
                                  calibration_candidates=[candidate])
            try:
                self.assertIn("双模型", window.windowTitle())
                self.assertIsNotNone(window.candidate_engine)
                self.assertEqual(len(window.candidate_actors), len(window.actors))
                bounds = window.plotter.bounds
                self.assertGreater(bounds[3] - bounds[2], 1.6)
                self.assertNotIn("right_upper_arm", window.engine.continuous_basis)
                self.assertIn("right_upper_arm", window.candidate_engine.continuous_basis)
                self.assertTrue(any("你的映射" in label.text() for label in
                                    window.workspace_splitter.widget(0).findChildren(QtWidgets.QLabel)))
                self.assertFalse(window.combos["right_upper_arm"].isEnabled())
                self.assertFalse(window.mapping_buttons["right_upper_arm"].isEnabled())
                source.poll_timed = lambda: [(1, SimpleNamespace(
                    device_id="WT_TEST", roll=0, pitch=0, yaw=0))]
                window._poll()
                self.assertEqual(window.engine.counts["WT_TEST"], 1)
                self.assertEqual(window.candidate_engine.counts["WT_TEST"], 1)
                self.assertFalse(settings.exists())
            finally:
                window.close()

    def test_delayed_recording_starts_and_stops_automatically(self):
        class FakeSource:
            def seen_devices(self, max_age=3.0):
                return {}

            def close(self):
                pass

        recorder = Mock()
        recorder.path = Path("/tmp/example-session")
        recorder.imu_count = 40
        recorder.frame_count = 15
        recorder.dropped_frames = 0
        recorder.trimmed_imu_packets = 5
        recorder.trimmed_camera_frames = 3
        with TemporaryDirectory() as directory:
            recorder.path=Path(directory)
            with patch.object(FusionWindow, "start_camera"), patch(
                    "optusbproj_ubuntu.fusion_gui.FusionSessionRecorder",
                    return_value=recorder) as factory:
                window = FusionWindow(FakeSource(), Path(directory) / "settings.json", {}, {})
                try:
                    window.record_delay.setValue(2)
                    window.record_duration.setValue(5)
                    window._start_timed_session()
                    self.assertIsNone(window.session)
                    self.assertFalse(window.timed_session_button.isEnabled())
                    window._record_start_deadline = time.monotonic() - 0.1
                    window._update_record_schedule()
                    self.assertIs(window.session, recorder)
                    factory.assert_called_once()
                    self.assertIsNotNone(window._record_stop_deadline)
                    window._record_stop_deadline = time.monotonic() - 0.1
                    window._update_record_schedule()
                    self.assertIsNone(window.session)
                    recorder.close.assert_called_once()
                    self.assertIn("末尾 3 秒已剔除", window.record_schedule_status.text())
                    window._start_timed_session()
                    window._cancel_record_schedule()
                    factory.assert_called_once()
                    self.assertIsNone(window._record_start_deadline)
                finally:
                    window.close()

    def test_body_window_uses_socket_notifier_for_live_udp_source(self):
        import socket
        from optusbproj_ubuntu.gui import BodyWindow
        from wt901.gui_udp import GuiUdpSource

        raw = b"WT5500011381" + bytes(40) + b"\r\n"
        source = GuiUdpSource(port=0, host="127.0.0.1")
        with TemporaryDirectory() as directory:
            window = BodyWindow(source, Path(directory) / "settings.json")
            window.poll_timer.stop()
            try:
                self.assertIsNotNone(window._sock_notifier)
                self.assertTrue(window._sock_notifier.isEnabled())
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, patch.object(window, "_render_pose"):
                    sender.sendto(raw, source.sock.getsockname())
                    deadline = time.monotonic() + 1.0
                    while "WT5500011381" not in window.engine.packets and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.002)
                self.assertIn("WT5500011381", window.engine.packets)
                self.assertIn("WT5500011381", window.engine.received_at)
            finally:
                window.close()
                self.assertFalse(window._sock_notifier.isEnabled())
