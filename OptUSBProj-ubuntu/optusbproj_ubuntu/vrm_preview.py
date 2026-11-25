"""Read-only bridge from the motion preview to a local VRM canvas."""

import json
import time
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
}


class PoseBridge(QtCore.QObject):
    modelChanged = QtCore.Signal(str)
    sceneChanged = QtCore.Signal(str)
    replayChanged = QtCore.Signal(str)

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
    dialog = VrmPreview(None)
    dialog.bridge.replay_path = args.replay.resolve()
    dialog.show()
    raise SystemExit(app.exec())
