"""Camera coordination for the fusion window.

State stays on the window for dialog/replay compatibility; no GUI imports.
"""
from __future__ import annotations

from .rgbd_pose import MODEL_SOURCES



class FusionCameraController:
    def __init__(self, window, *, camera_factory, orbbec_type, pose_factory, webcam_factory=None):
        self.window = window
        self.camera_factory = camera_factory
        self.orbbec_type = orbbec_type
        self.pose_factory = pose_factory
        self.webcam_factory = webcam_factory
        self.releasing_pose = False
        self._release_controls = []

    def _sync_pose_sink(self, enabled):
        window = self.window
        camera = window.camera_worker
        pose = window.pose_worker
        if hasattr(window, 'visual_pose_filter'):
            window.visual_pose_filter.reset_stream()
        if pose is not None and getattr(window, 'vision_metadata', {}).get('backend') in ('instanthmr', 'fab'):
            pose.reset_input_stream()
        if camera is not None and hasattr(camera, 'set_pose_sink'):
            camera.set_pose_sink(pose.submit if enabled and pose is not None else None)

    def start_camera(self) -> None:
        window = self.window
        if window.camera_worker is not None or window.replay_mode:
            return
        if window.camera_source == "calibrated_webcam":
            settings = getattr(window, 'vision_metadata', {}) or getattr(window, 'sam_settings', None) or {}
            options = dict(fps=window.rgbd_rate.value(), warmup=window.rgbd_warmup, parent=window)
            if settings.get('studio'):
                options['studio'] = settings['studio']
            worker = self.webcam_factory(**options)
            window.last_rgbd_observation = None
            window.rgbd_timer.start()
        elif window.camera_source == "orbbec":
            capture_mode = getattr(window, 'camera_capture_mode', None)
            options = {"mode": capture_mode.currentData()} if capture_mode is not None else {}
            if (options.get("mode") == "rgb" and window.rgbd_pose_enabled.isChecked()
                    and not window.sam_source.isChecked()):
                window.pose_status.setText("仅 RGB 需要先加载单目姿态模型；二维＋深度请选择 RGB-D。")
                return
            worker = self.orbbec_type(window.orbbec_python, fps=window.rgbd_rate.value(),
                                  warmup=window.rgbd_warmup, parent=window, **options)
            window.last_rgbd_observation = None
            window.rgbd_timer.start()
        else:
            worker = self.camera_factory(window.camera_index, window.model_path,
                                  backend=window.backend, parent=window,
                                  capture_observations=True)
            worker.frame_ready.connect(window._on_preview)
            worker.observation_ready.connect(window._on_observation)
        worker.error.connect(window._on_camera_error)
        worker.finished.connect(window._on_camera_finished)
        window.camera_worker = worker
        self._sync_pose_sink(window.rgbd_pose_enabled.isChecked())
        window.camera_source_combo.setEnabled(False)
        window.rgbd_rate.setEnabled(False)
        if hasattr(window, "camera_capture_mode"):
            window.camera_capture_mode.setEnabled(False)
        window._camera_failed = False
        window.start_camera_button.setEnabled(False)
        window.stop_camera_button.setEnabled(True)
        window.camera_status.setText(
            f"正在打开 Gemini / 预热 {window.rgbd_warmup:g} 秒…" if window.camera_source == "orbbec"
            else "正在打开已标定前置摄像头 / 仅 RGB…" if window.camera_source == "calibrated_webcam"
            else f"正在打开摄像头 {window.camera_index} / {window.backend}…")
        worker.start()


    def _change_camera_source(self):
        window = self.window
        window.camera_source = window.camera_source_combo.currentData()
        window.palm_visual_button.setEnabled(not window.replay_mode and window.camera_source=='orbbec')
        supported = window.camera_source in ('orbbec', 'calibrated_webcam')
        for name in ('visual_wearing_button', 'reuse_calibration_button', 'combined_calibration_button'):
            getattr(window, name).setEnabled(not window.replay_mode and supported)
        window.rgbd_pose_enabled.setChecked(False)
        window.rgbd_pose_enabled.setEnabled(supported and not window.replay_mode)
        if hasattr(window, 'camera_capture_mode'):
            if window.camera_source == 'calibrated_webcam':
                window.camera_capture_mode.setCurrentIndex(window.camera_capture_mode.findData('rgb'))
            window.camera_capture_mode.setEnabled(window.camera_source == 'orbbec' and not window.replay_mode)
            window._change_capture_mode()
        if hasattr(window, 'sam_pose_runtime'):
            import uuid
            window.vision_epoch = uuid.uuid4().hex
            window._vision_changed = True
            if window.pose_worker is not None:
                window.pose_worker.select_target(None, 'auto', window.vision_epoch)
            else:
                window.person_target.reset(mode='auto', selection_id=window.vision_epoch)
            window._person_candidates = []
            window._person_frame_ns = None
            window.person_combo.clear()
            window.person_restore_ack.setChecked(False)
            window.sam_pose_runtime.invalidate('相机来源变化，请重新采集参考')
            window.live_fusion.invalidate('相机来源变化，请重新相机标定')
            window.last_rgbd_observation = window.last_pose_estimate = None



    def _set_rgbd_pose(self, enabled):
        window = self.window
        if self.releasing_pose:
            if enabled:
                window.rgbd_pose_enabled.blockSignals(True)
                window.rgbd_pose_enabled.setChecked(False)
                window.rgbd_pose_enabled.blockSignals(False)
            return
        if window.replay_mode:
            return
        if not enabled:
            self._sync_pose_sink(False)
            keep_sam = window.sam_source.isChecked() and window.pose_worker is not None
            backend = getattr(window, 'vision_metadata', {}).get('backend')
            name = MODEL_SOURCES.get(backend, 'SAM')
            if window.pose_worker is not None and not keep_sam:
                window.pose_worker.stop()
            window.pose_status.setText(
                f"三维观测已暂停；{name} 模型保留，重新勾选即可继续；相机继续采集"
                if keep_sam else "视觉观测已关闭；相机继续采集")
            window.last_pose_estimate = None
            if window.pose_dialog is not None:
                window.pose_dialog.canvas.estimate = None
                window.pose_dialog.canvas.update()
                window.pose_dialog.status.setText("观测已关闭，表格是最后一次历史结果")
            return
        if window.camera_source not in ("orbbec", "calibrated_webcam"):
            window.pose_status.setText("三维观测需要 Gemini 或已标定前置摄像头")
            return
        capture_mode = getattr(window, 'camera_capture_mode', None)
        if (window.camera_source == 'calibrated_webcam' or (capture_mode is not None and capture_mode.currentData() == 'rgb')) and not window.sam_source.isChecked():
            window.rgbd_pose_enabled.blockSignals(True)
            window.rgbd_pose_enabled.setChecked(False)
            window.rgbd_pose_enabled.blockSignals(False)
            window.pose_status.setText("仅 RGB 不提供深度测量；请加载单目姿态模型或停止相机并切换 RGB-D。")
            return
        if window.pose_worker is None:
            worker = self.pose_factory(window,config=window.vision_config,vision_epoch=window.vision_epoch,target=window.person_target)
            worker.error.connect(lambda message: window._on_pose_error(message) if worker is window.pose_worker else None)
            worker.status.connect(lambda message: window.pose_status.setText(message) if worker is window.pose_worker and not self.releasing_pose else None)
            worker.finished.connect(window._on_pose_finished)
            window.pose_worker = worker
            if hasattr(worker, 'result_ready') and hasattr(window, '_pose_ready'):
                worker.result_ready.connect(window._pose_ready)
            worker.start()
        self._sync_pose_sink(True)

    def release_pose_model(self):
        window = self.window
        if self.releasing_pose:
            return
        self.releasing_pose = True
        self._sync_pose_sink(False)
        self._release_controls = []
        for name in ('sam_config_button', 'instant_start_button', 'fab_start_button', 'sam_legacy_button',
                     'sam_release_button', 'rgbd_pose_enabled'):
            control = getattr(window, name, None)
            if control is not None:
                self._release_controls.append((control, control.isEnabled()))
                control.setEnabled(False)
        if hasattr(window, 'sam_mesh_enabled'):
            window.sam_mesh_enabled.setChecked(False)
        window.rgbd_pose_enabled.setChecked(False)
        window.last_pose_estimate = None
        if window.pose_worker is not None:
            window.pose_status.setText("正在释放视觉模型…完成后可重新加载并预热")
            window.pose_worker.stop()
        else:
            self._finish_pose_release()

    def _finish_pose_release(self):
        self.releasing_pose = False
        for control, enabled in self._release_controls:
            control.setEnabled(enabled)
        self._release_controls = []
        self.window.pose_status.setText(
            "视觉模型已释放；可重新加载 SAM、InstantHMR 或 FAB。原始相机采集继续。")


    def _on_pose_error(self, message):
        window = self.window
        self._sync_pose_sink(False)
        if hasattr(window,'sam_mesh_enabled'):window.sam_mesh_enabled.setChecked(False)
        window.rgbd_pose_enabled.blockSignals(True)
        window.rgbd_pose_enabled.setChecked(False)
        window.rgbd_pose_enabled.blockSignals(False)
        window.pose_status.setText(message+"；原始采集不受影响")
        window.last_pose_estimate = None


    def _on_pose_finished(self):
        window = self.window
        self._sync_pose_sink(False)
        worker, window.pose_worker = window.pose_worker, None
        if worker is not None:
            worker.deleteLater()
        if self.releasing_pose:
            self._finish_pose_release()
            return
        # A quick off/on waits for the old thread to release its GPU sessions.
        if window.rgbd_pose_enabled.isChecked() and window.camera_worker is not None:
            window._set_rgbd_pose(True)


    def stop_camera(self) -> None:
        window = self.window
        if window.camera_worker is not None:
            window.rgbd_pose_enabled.setChecked(False)
            if window.camera_source in ("orbbec", "calibrated_webcam") and window.session is not None:
                window._stop_session()
            window.camera_worker.stop()
            window.stop_camera_button.setEnabled(False)
            window.camera_status.setText("正在停止相机…")


    def _on_camera_error(self, message: str) -> None:
        window = self.window
        window._camera_failed = True
        window.camera_status.setText(message)
        if window.camera_source in ("orbbec", "calibrated_webcam") and window.session is not None:
            window.session.error = f"RGB-D 采集中断：{message}"
            window._stop_session()


    def _on_camera_finished(self) -> None:
        window = self.window
        window.live_fusion.invalidate('相机停止/重启，需重新标定')
        window.rgbd_pose_enabled.setChecked(False)
        window.rgbd_timer.stop()
        worker = window.camera_worker
        if isinstance(worker, self.orbbec_type) and window.session is not None:
            window.session.error = window.session.error or "RGB-D 采集进程提前结束"
            window._stop_session()
        window.camera_worker = None
        if worker is not None:
            worker.deleteLater()
        window.start_camera_button.setEnabled(not window.replay_mode)
        window.stop_camera_button.setEnabled(False)
        window.camera_source_combo.setEnabled(not window.replay_mode and window.session is None)
        window.rgbd_rate.setEnabled(not window.replay_mode and window.session is None)
        if hasattr(window, "camera_capture_mode"):
            window.camera_capture_mode.setEnabled(not window.replay_mode and window.session is None and window.camera_source == "orbbec")
        if not window._camera_failed:
            window.camera_status.setText("相机已停止")

