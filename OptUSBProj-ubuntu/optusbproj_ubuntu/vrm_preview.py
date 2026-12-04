"""Read-only bridge from the motion preview to a local VRM canvas."""

import csv
import json
import time
from collections import deque
from itertools import islice
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .skeleton import PARTS

PROJECT = Path(__file__).resolve().parents[1]
WEB = PROJECT / "vrm_preview"
MODELS = PROJECT.parent / "assets" / "3d_models_vrm"
DEFAULT_MODEL = MODELS / "7441299522613423042.vrm"
DEFAULT_SCENE = WEB / "scenes" / "afternoon-studio.glb"
SOURCE_LABELS = {
    "imu": "IMU",
    "sam": "SAM 3D Body",
    "sam_hand_imu": "SAM 3D Body + 手背 IMU",
    "instanthmr": "InstantHMR",
    "instanthmr_hand_imu": "InstantHMR + 手背 IMU",
    "fab": "FAB",
    "fab_hand_imu": "FAB + 手背 IMU",
}


class PoseBridge(QtCore.QObject):
    modelChanged = QtCore.Signal(str)
    sceneChanged = QtCore.Signal(str)
    replayChanged = QtCore.Signal(str)
    liveChanged = QtCore.Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.path = DEFAULT_MODEL
        self.replay_path = None
        self.sequence = 0
        self.source = "imu"
        self.matrices = None
        self.expires_at = None
        self.status = "等待姿态"
        self._payload = None
        self.live_enabled = False
        self.live_tracker = None
        self.live_context = None
        self.live_seq = 0
        self.live_packet = {}
        self.live_trace = deque(maxlen=18000)
        self.live_sample = None
        self.live_in_flight = None
        self.live_sent = 0
        self.live_timing_at = 0
        self.live_watchdog = QtCore.QTimer(self)
        self.live_watchdog.setInterval(100)
        self.live_watchdog.timeout.connect(self._watch_live)

    def publish(self, source, matrices, status="", expires_at=None):
        if matrices is not None and expires_at is not None and time.monotonic() >= expires_at:
            matrices, status, expires_at = None, "姿态已过期，保持最后画面", None
        if (source == self.source and matrices is self.matrices
                and status == self.status and expires_at == self.expires_at):
            return
        self.sequence += 1
        self.source = source
        self.matrices = matrices
        self.expires_at = expires_at
        self.status = status
        self._payload = None

    @QtCore.Slot(result=str)
    def modelUrl(self):
        return QtCore.QUrl.fromLocalFile(str(self.path)).toString() if self.path.is_file() else ""

    @QtCore.Slot(result=str)
    def replayUrl(self):
        if self.replay_path is None:
            return ""
        return QtCore.QUrl.fromLocalFile(str(self.replay_path)).toString()

    @QtCore.Slot(int, result=str)
    def latest(self, previous):
        if not self.parent().isVisible():
            return ""
        if self.matrices is not None and self.expires_at is not None and time.monotonic() >= self.expires_at:
            self.publish(self.source, None, "姿态已过期，保持最后画面")
        if previous == self.sequence:
            return ""
        if self._payload is None:
            packet = {"seq": self.sequence, "source": SOURCE_LABELS[self.source],
                      "status": self.status}
            if self.matrices is not None:
                from scipy.spatial.transform import Rotation
                quaternions = Rotation.from_matrix(
                    [matrix[:3, :3] for matrix in self.matrices]
                ).as_quat()
                packet["rotations"] = {
                    part.key: quat.tolist() for part, quat in zip(PARTS, quaternions)
                }
            self._payload = json.dumps(packet)
        return self._payload

    def _live_owner_context(self):
        window = self.parent().parentWidget()
        if window is None or getattr(window, "replay_mode", True):
            return None, "实时移动需要主窗口的 Gemini RGB-D 与 Fast SAM 或 FAB"
        if window.camera_source != "orbbec" or window.camera_capture_mode.currentData() != "rgbd":
            return None, "请选择 Gemini 336L 和 RGB-D 采集模式"
        if window.camera_worker is None or not window.rgbd_pose_enabled.isChecked():
            return None, "请启动相机并开启 Fast SAM 或 FAB 视觉观测"
        stage = getattr(window, 'visual_pose_filter', None)
        return (window.vision_epoch, window.camera_worker.capture_epoch,
                stage.selection[0] if stage else 'one_euro'), ""

    def _publish_live(self, status, frame=None, sample=None):
        packet = dict(status=status, frame=frame)
        if frame is None and all(self.live_packet.get(key) == val for key, val in packet.items()):
            return
        self.live_seq += 1
        self.live_packet = {**packet, "seq": self.live_seq}
        self.live_sample = sample
        self._send_live()

    def _send_live(self):
        # Keep only the latest pending packet while the web view consumes one.
        if not self.live_enabled or self.live_in_flight is not None or self.live_sent == self.live_seq:
            return
        if self.live_sample is not None and time.monotonic_ns() - self.live_sample[0] > 500_000_000:
            self.interrupt_live("视觉暂时中断 · 保持画面")
            return
        self.live_sent = self.live_seq
        self.live_in_flight = (self.live_sent, self.live_sample, time.monotonic_ns())
        self.liveChanged.emit(json.dumps(self.live_packet, allow_nan=False, separators=(",", ":")))

    @QtCore.Slot(bool)
    def setLiveEnabled(self, enabled):
        if self.live_enabled == enabled:
            return
        self.live_enabled = enabled
        self.live_tracker = None
        self.live_context = None
        self.live_floor = None
        self.live_in_flight = None
        if enabled:
            self.live_sent = 0
            self.live_watchdog.start()
        else:
            self.live_watchdog.stop()
        self._publish_live("点击「校准并跟随」，先让全身与脚边地面入镜")
        if enabled:
            self._send_live()

    @QtCore.Slot()
    def calibrateLive(self):
        if not self.live_enabled:
            return
        from .vrm_live import LiveVrmMotion

        context, status = self._live_owner_context()
        self.live_context = context
        self.live_tracker = LiveVrmMotion() if context else None
        self.live_floor = None
        self.live_floor_attempt = 0
        self.live_last_capture = None
        self.live_begin = time.monotonic_ns() + 3_000_000_000
        self.live_trace.clear()
        self.live_timing_at = 0
        self.live_in_flight = None
        self._publish_live(status or "3 秒后采集 · 请正对相机、双臂自然下垂")

    def interrupt_live(self, status, capture_ns=None):
        if self.live_tracker is not None:
            if capture_ns is not None and self.live_tracker.stamp is not None and capture_ns <= self.live_tracker.stamp:
                return
            self.live_tracker.interrupt()
        self._publish_live(status)

    def _check_live_context(self):
        context, status = self._live_owner_context()
        if context != self.live_context and self.live_context is not None:
            self.live_tracker = None
            self.live_context = None
            self._publish_live(status or "视觉会话已变更 · 请重新校准")
        elif status:
            self._publish_live(status)
        return context

    def update_live(self, estimate, observation):
        if not self._check_live_context() or self.live_tracker is None:
            return
        now = time.monotonic_ns()
        if estimate.captured_mono_ns < self.live_begin:
            seconds = max(0., (self.live_begin - now) / 1e9)
            status = f"准备校准 · 余 {seconds:.1f} 秒" if seconds else "等待倒计时后的第一帧"
            self._publish_live(status)
            return
        diagnostics = estimate.diagnostics
        if (diagnostics.get("vision_epoch") != self.live_context[0]
                or diagnostics.get("observation_source") not in ("sam3d", "fab", "instanthmr")
                or not diagnostics.get("sam_single_person")):
            self.interrupt_live("需要 Fast SAM、InstantHMR 或 FAB 的单人结果 · 保持画面")
            return
        if not 0 <= now - estimate.captured_mono_ns <= 500_000_000:
            self.interrupt_live("姿态过期 · 保持画面")
            return
        self.live_last_capture = estimate.captured_mono_ns
        from .vrm_live import camera_floor
        import numpy as np

        try:
            height, width = estimate.frame_rgb.shape[:2]
            foot = np.asarray(diagnostics["vrm_foot_pixels"])
            if (foot.shape != (8, 2) or not np.isfinite(foot).all()
                    or (foot < 4).any() or (foot > [width - 4, height - 4]).any()):
                raise ValueError("双脚需要完整入镜")
            if self.live_floor is None:
                if (observation is None or observation.rgbd is None
                        or not 0 <= now - observation.captured_mono_ns < 500_000_000):
                    raise ValueError("等待有效 RGB-D 地面深度")
                if now - self.live_floor_attempt < 350_000_000:
                    return
                self.live_floor_attempt = now
                self.live_floor = camera_floor(observation)
            frame, status = self.live_tracker.update(estimate, self.live_floor)
        except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
            if self.live_tracker.basis is None:
                self.live_floor = None
            self.interrupt_live(f"{exc} · 保持画面")
            return
        ready = time.monotonic_ns()
        sample = None if frame is None else (estimate.captured_mono_ns, estimate.completed_mono_ns,
                                             ready, frame["support"], frame["resumed"])
        self._publish_live(status, frame, sample)

    def _watch_live(self):
        if not self.live_enabled or not self.parent().isVisible():
            return
        self._check_live_context()
        if (self.live_packet.get("frame") is not None
                and time.monotonic_ns() - self.live_last_capture > 500_000_000):
            self.interrupt_live("视觉暂时中断 · 保持画面")

    @QtCore.Slot(int, bool, result=str)
    def liveConsumed(self, sequence, rendered):
        pending = self.live_in_flight
        if not self.live_enabled or pending is None or sequence != pending[0]:
            return ""
        self.live_in_flight = None
        _, sample, sent = pending
        submitted = time.monotonic_ns()
        self._send_live()
        if sample is None or not rendered:
            return ""
        captured, completed, ready, support, resumed = sample
        self.live_trace.append((sequence, captured, completed, ready, submitted,
                                (submitted - captured) / 1e6, *support, resumed, sent))
        if submitted - self.live_timing_at < 750_000_000:
            return ""
        self.live_timing_at = submitted
        samples = list(islice(reversed(self.live_trace), 32))
        recent = sorted(row[5] for row in samples)
        span = samples[0][1] - samples[-1][1]
        rate = f" · 姿态送达 {(len(samples) - 1) * 1e9 / span:.1f} Hz" if span > 0 else ""
        return f"帧龄 {recent[len(recent) // 2]:.0f} ms P50 / {recent[int(.95 * (len(recent) - 1))]:.0f} ms P95{rate}"

    @QtCore.Slot(result=str)
    def saveLiveTrace(self):
        if not self.live_trace:
            return "尚无实时渲染记录"
        folder = PROJECT / "recordings" / "vrm_live"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}.csv"
            with path.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("sequence", "capture_host_ns", "sam_ready_ns", "pose_ready_ns",
                                 "render_ack_ns", "age_ms", "left_support", "right_support", "resumed",
                                 "qt_sent_ns"))
                writer.writerows(self.live_trace)
        except OSError as exc:
            return f"保存失败：{exc}"
        return f"诊断已保存到 {path.relative_to(PROJECT)}"


class VrmPreview(QtWidgets.QDialog):
    def __init__(self, parent):
        from PySide6.QtWebChannel import QWebChannel
        from PySide6.QtWebEngineWidgets import QWebEngineView

        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("WT901 · VRM 动捕预览")
        self.resize(850, 660)
        self.bridge = PoseBridge(self)
        layout = QtWidgets.QVBoxLayout(self)
        assets = QtWidgets.QHBoxLayout()
        choose = QtWidgets.QPushButton("选择 VRM 模型…")
        choose.clicked.connect(self.choose_model)
        choose_scene = QtWidgets.QPushButton("选择 GLB 场景…")
        choose_scene.clicked.connect(self.choose_scene)
        choose_replay = QtWidgets.QPushButton("打开姿态回放…")
        choose_replay.clicked.connect(self.choose_replay)
        assets.addWidget(choose)
        assets.addWidget(choose_scene)
        assets.addWidget(choose_replay)
        assets.addStretch()
        layout.addLayout(assets)
        self.scene_directory = DEFAULT_SCENE.parent
        self.view = QWebEngineView(self)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("poseBridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        layout.addWidget(self.view, 1)
        self.view.setUrl(QtCore.QUrl.fromLocalFile(str(WEB / "index.html")))

    def choose_model(self):
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 VRM 模型", str(self.bridge.path.parent), "VRM 模型 (*.vrm)"
        )
        if file:
            self.bridge.path = Path(file)
            self.bridge.modelChanged.emit(self.bridge.modelUrl())

    def choose_scene(self):
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 GLB 场景", str(self.scene_directory), "glTF 场景 (*.glb)"
        )
        if file:
            self.scene_directory = Path(file).parent
            self.bridge.sceneChanged.emit(QtCore.QUrl.fromLocalFile(file).toString())

    def choose_replay(self):
        current = self.bridge.replay_path
        folder = current.parent if current else PROJECT / "recordings"
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "打开姿态回放", str(folder), "WT901 姿态回放 (*.json)"
        )
        if file:
            self.bridge.replay_path = Path(file)
            self.bridge.replayChanged.emit(self.bridge.replayUrl())


def open_preview(window):
    current = getattr(window, "vrm_preview", None)
    if current is None:
        if not (WEB / "dist" / "viewer.js").is_file():
            QtWidgets.QMessageBox.information(
                window, "VRM 动捕预览",
                f"首次使用需构建网页资源。请在 {WEB} 中运行 npm ci 和 npm run build。"
            )
            return
        try:
            current = VrmPreview(window)
        except ImportError as exc:
            QtWidgets.QMessageBox.warning(window, "VRM 动捕预览", f"Qt 网页组件不可用：{exc}")
            return
        window.vrm_preview = current
        current.finished.connect(lambda _: setattr(window, "vrm_preview", None))
    current.show()
    current.raise_()
    current.activateWindow()
    window._render_dirty = True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="独立打开 VRM 离线回放预览")
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    if not args.replay.is_file():
        parser.error("回放文件不存在")
    if not (WEB / "dist" / "viewer.js").is_file():
        parser.error(f"请先在 {WEB} 构建网页资源")
    app = QtWidgets.QApplication([])
    from .ui_theme import apply_studio_theme
    apply_studio_theme(app)
    dialog = VrmPreview(None)
    dialog.bridge.replay_path = args.replay.resolve()
    dialog.show()
    raise SystemExit(app.exec())
