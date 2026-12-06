"""Configurable AprilTag (tag36h11) experiment manager inside MotionMirror Studio.

Provides:
1. Configurable Part <-> AprilTag ID & size table (default: L-UA 23, R-UA 20, L-FA 22, R-FA 21, 80 mm)
2. Live low-rate (4 Hz) 4-Tag visibility monitor (edge px, reproj RMS, IPPE ambiguity)
3. Stage 0 independent small-amplitude AX=XB hand-eye calibration (Tag <-> IMU R_ST)
4. Structured 5-minute periodic-checkpoint experiment recorder with phase_markers.jsonl
5. One-click offline 4-condition causal evaluation & report figure generation
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PySide6 import QtCore, QtGui, QtWidgets
import numpy as np

from .rgbd_fusion import ARM_SEGMENTS


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "experiments" / "imu_rgbd_eval"
DEFAULT_CONFIG_PATH = EVAL_ROOT / "protocol_config.json"
DEFAULT_EXTRINSICS_PATH = EVAL_ROOT / "hardware" / "tag_imu_extrinsics.json"
DEFAULT_DATA_ROOT = EVAL_ROOT / "data"
PREFERRED_EXTERNAL_DATA_ROOT = Path("/run/media/hzb/Data/WT901_imu_rgbd_eval")


def resolve_data_root(config: dict) -> Path:
    """Choose configured data root, preferring mounted Data drive to protect system disk."""
    rec = (config or {}).get("recording") or {}
    configured = str(rec.get("data_root") or "").strip()
    if configured:
        cand = Path(configured)
        if cand.is_absolute():
            # Use configured absolute path when its mount point / existing ancestor is writable.
            probe = cand
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            if probe != Path("/") and probe.exists():
                return cand
    pref = Path(str(rec.get("preferred_external_root") or PREFERRED_EXTERNAL_DATA_ROOT))
    if pref.parent.exists():
        return pref
    if configured:
        cand = Path(configured)
        return cand if cand.is_absolute() else (REPO_ROOT / cand)
    return DEFAULT_DATA_ROOT


def format_free_space(path: Path) -> str:
    try:
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        return f"剩余 {free_gb:.1f} GB / {total_gb:.0f} GB"
    except Exception:
        return "空间未知"

PART_ORDER = ("left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm")
PART_LABELS = {
    "left_upper_arm": "左上臂",
    "right_upper_arm": "右上臂",
    "left_forearm": "左前臂",
    "right_forearm": "右前臂",
}
DEFAULT_PART_TO_TAG = {
    "left_upper_arm": 23,
    "right_upper_arm": 20,
    "left_forearm": 22,
    "right_forearm": 21,
}
AXIS_CHOICES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def _ensure_eval_path() -> None:
    if str(EVAL_ROOT) not in sys.path:
        sys.path.insert(0, str(EVAL_ROOT))


def load_protocol_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "format": "wt901-imu-rgbd-apriltag-protocol-v1",
        "apriltag": {
            "family": "tag36h11",
            "detector": "apriltag3",
            "quad_decimate": 1.0,
            "decode_sharpening": 0.25,
            "default_size_mm": 80.0,
            "part_to_tag_id": dict(DEFAULT_PART_TO_TAG),
            "tag_sizes_mm": {str(tid): 80.0 for tid in DEFAULT_PART_TO_TAG.values()},
        },
        "recording": {
            "save_depth_maps": False,
            "jpeg_quality": 92,
            "tail_trim_seconds": 0.0,
            "data_root": "experiments/imu_rgbd_eval/data",
            "hardware_extrinsics_path": "experiments/imu_rgbd_eval/hardware/tag_imu_extrinsics.json",
        },
        "protocol_5min_checkpoints": [],
    }


def save_protocol_config(config: dict, path: Path = DEFAULT_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class _BackgroundWorker(QtCore.QThread):
    finished_result = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


def annotate_apriltag_qimage(
    rgb: np.ndarray,
    found_tags: dict[int, dict],
    cfg: dict,
    *,
    k: np.ndarray | None = None,
    d: np.ndarray | None = None,
    mirror: bool = False,
    banner_text: str = "",
    progress_text: str = "",
) -> QtGui.QImage:
    """Render an annotated RGB QImage with tag quads, 3D axes, quality pills, and HUD."""
    import cv2

    frame = np.ascontiguousarray(cv2.flip(rgb, 1) if mirror else rgb)
    h, w = frame.shape[:2]
    qimg = QtGui.QImage(frame.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888).copy()

    part_to_tag = cfg.get("part_to_tag_id") or DEFAULT_PART_TO_TAG
    tag_to_part = {int(tid): part for part, tid in part_to_tag.items()}
    tag_sizes = cfg.get("tag_sizes_mm") or {}
    default_size = float(cfg.get("default_size_mm", 80.0))

    def map_pt(pt) -> QtCore.QPointF:
        x, y = float(pt[0]), float(pt[1])
        if mirror:
            x = (w - 1.0) - x
        return QtCore.QPointF(x, y)

    painter = QtGui.QPainter(qimg)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)

    label_font = QtGui.QFont()
    label_font.setPointSize(max(10, int(round(h / 52.0))))
    label_font.setBold(True)
    painter.setFont(label_font)
    fm = QtGui.QFontMetrics(label_font)

    good_count = 0
    for tid, info in sorted(found_tags.items()):
        tid_int = int(tid)
        part = tag_to_part.get(tid_int)
        part_text = PART_LABELS.get(part, f"未配置") if part else "未配置"
        valid = bool(info.get("valid"))
        ambig = bool(info.get("ambiguous"))
        min_edge = float(info.get("min_edge_px", 0.0))
        err_px = float(info.get("error_px", 999.0))

        if not valid:
            color = QtGui.QColor("#ef4444")
            tag_status = f"无效({info.get('reason', '')})"
        elif part is None:
            color = QtGui.QColor("#94a3b8")
            tag_status = f"{min_edge:.0f}px"
        elif ambig or min_edge < 24.0 or err_px > 1.5:
            color = QtGui.QColor("#f59e0b")
            tag_status = f"{'⚠双解' if ambig else '⚠偏弱'} {min_edge:.0f}px/{err_px:.2f}px"
        else:
            color = QtGui.QColor("#22c55e")
            tag_status = f"✓ {min_edge:.0f}px/{err_px:.2f}px"
            good_count += 1

        corners = info.get("corners_px")
        if corners is not None and len(corners) == 4:
            poly = QtGui.QPolygonF([map_pt(p) for p in corners])
            painter.setPen(QtGui.QPen(color, max(2.5, h / 240.0)))
            painter.setBrush(QtGui.QColor(color.red(), color.green(), color.blue(), 35))
            painter.drawPolygon(poly)

            # Draw 3D coordinate axes (+X red, +Y green, +Z blue) when valid pose exists.
            if valid and k is not None and d is not None and "rvec" in info and "tvec_m" in info:
                try:
                    size_m = float(tag_sizes.get(str(tid_int), tag_sizes.get(tid_int, default_size))) / 1000.0
                    axis_len = 0.65 * size_m
                    axis_3d = np.array(
                        [[0.0, 0.0, 0.0], [axis_len, 0.0, 0.0], [0.0, axis_len, 0.0], [0.0, 0.0, axis_len]],
                        dtype=float,
                    )
                    rvec = np.asarray(info["rvec"], dtype=float).reshape(3, 1)
                    tvec = np.asarray(info["tvec_m"], dtype=float).reshape(3, 1)
                    proj, _ = cv2.projectPoints(axis_3d, rvec, tvec, k, d)
                    pts2d = [map_pt(p) for p in proj.reshape(4, 2)]
                    for idx, ax_color in ((1, "#ef4444"), (2, "#22c55e"), (3, "#3b82f6")):
                        painter.setPen(QtGui.QPen(QtGui.QColor(ax_color), max(2.5, h / 240.0)))
                        painter.drawLine(pts2d[0], pts2d[idx])
                except Exception:
                    pass

            # Label pill anchored above top corner of tag
            xs = [p.x() for p in poly]
            ys = [p.y() for p in poly]
            text = f"{part_text} #{tid_int} · {tag_status}"
            rect = fm.boundingRect(text)
            pad_x, pad_y = 8, 4
            pill_w = rect.width() + 2 * pad_x
            pill_h = rect.height() + 2 * pad_y
            px = max(6.0, min(w - pill_w - 6.0, (min(xs) + max(xs) - pill_w) * 0.5))
            py = max(6.0, min(ys) - pill_h - 6.0)
            pill = QtCore.QRectF(px, py, pill_w, pill_h)
            painter.setPen(QtGui.QPen(color, 1.5))
            painter.setBrush(QtGui.QColor(15, 23, 42, 210))
            painter.drawRoundedRect(pill, 5.0, 5.0)
            painter.setPen(QtGui.QColor("#f8fafc"))
            painter.drawText(pill, QtCore.Qt.AlignmentFlag.AlignCenter, text)

    # Top-left HUD badge: 4-Tag readiness
    hud_color = QtGui.QColor("#22c55e") if good_count == len(PART_ORDER) else QtGui.QColor("#f59e0b")
    hud_text = f"AprilTag 清晰: {good_count}/{len(PART_ORDER)}"
    if mirror:
        hud_text += " · 镜像"
    hud_rect = fm.boundingRect(hud_text)
    hud_box = QtCore.QRectF(12.0, 12.0, min(w - 24.0, hud_rect.width() + 24.0), hud_rect.height() + 14.0)
    painter.setPen(QtGui.QPen(hud_color, 1.8))
    painter.setBrush(QtGui.QColor(15, 23, 42, 215))
    painter.drawRoundedRect(hud_box, 7.0, 7.0)
    painter.setPen(QtGui.QColor("#f8fafc"))
    painter.drawText(
        hud_box.adjusted(10.0, 0.0, -10.0, 0.0),
        QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
        hud_text,
    )

    # Top-right HUD badge: total elapsed / remaining time during 5-min trial
    if progress_text:
        p_rect = fm.boundingRect(progress_text)
        p_w = min(w * 0.45, p_rect.width() + 24.0)
        p_box = QtCore.QRectF(w - p_w - 12.0, 12.0, p_w, p_rect.height() + 14.0)
        painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.8))
        painter.setBrush(QtGui.QColor(15, 23, 42, 215))
        painter.drawRoundedRect(p_box, 7.0, 7.0)
        painter.setPen(QtGui.QColor("#f8fafc"))
        painter.drawText(p_box, QtCore.Qt.AlignmentFlag.AlignCenter, progress_text)

    # Large high-contrast bottom-center prompt banner (readable at 1.4-2.0 m distance)
    if banner_text:
        banner_font = QtGui.QFont()
        banner_font.setPointSize(max(12, int(round(h / 30.0))))
        banner_font.setBold(True)
        painter.setFont(banner_font)
        bfm = QtGui.QFontMetrics(banner_font)
        if "定点" in banner_text or "CP" in banner_text:
            b_accent = QtGui.QColor("#22c55e")
            b_bg = QtGui.QColor(6, 78, 59, 225)
        elif "倒计时" in banner_text or "即将进入" in banner_text:
            b_accent = QtGui.QColor("#f59e0b")
            b_bg = QtGui.QColor(120, 53, 15, 225)
        elif "遮挡" in banner_text:
            b_accent = QtGui.QColor("#ef4444")
            b_bg = QtGui.QColor(127, 29, 29, 225)
        else:
            b_accent = QtGui.QColor("#38bdf8")
            b_bg = QtGui.QColor(15, 23, 42, 225)
        b_h = max(44.0, bfm.height() + 22.0)
        b_rect = QtCore.QRectF(16.0, h - b_h - 14.0, w - 32.0, b_h)
        painter.setPen(QtGui.QPen(b_accent, 2.2))
        painter.setBrush(b_bg)
        painter.drawRoundedRect(b_rect, 9.0, 9.0)
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(
            b_rect.adjusted(14.0, 0.0, -14.0, 0.0),
            QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap,
            banner_text,
        )
    painter.end()
    return qimg


class _AprilTagPreviewCanvas(QtWidgets.QWidget):
    """Aspect-ratio-preserving live preview widget for annotated AprilTag frames."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._image: QtGui.QImage | None = None
        self._placeholder = "等待 Orbbec 相机图像…\n请先在主界面点击「启动相机」"
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)

    def set_image(self, image: QtGui.QImage | None, placeholder: str | None = None) -> None:
        self._image = image
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#0f172a"))
        if self._image is None or self._image.isNull():
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(self.rect().adjusted(16, 16, -16, -16), QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap, self._placeholder)
            painter.end()
            return
        target = self.rect()
        scaled = self._image.scaled(
            target.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        x = (target.width() - scaled.width()) // 2
        y = (target.height() - scaled.height()) // 2
        painter.drawImage(x, y, scaled)
        painter.end()


class AprilTagPreviewWindow(QtWidgets.QDialog):
    """Detachable standalone large-window / full-screen live camera preview for AprilTag alignment."""

    dock_requested = QtCore.Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("AprilTag 实时相机预览（独立大窗 · 支持副屏与全屏）")
        self.resize(1180, 680)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        self.mirror_check = QtWidgets.QCheckBox("镜像显示")
        self.mirror_check.setChecked(True)
        self.ontop_check = QtWidgets.QCheckBox("窗口置顶")
        self.ontop_check.toggled.connect(self._toggle_on_top)
        self.status_label = QtWidgets.QLabel("等待实时相机图像…")
        self.fullscreen_btn = QtWidgets.QPushButton("全屏显示 (F11)")
        self.fullscreen_btn.clicked.connect(self._toggle_fullscreen)
        self.dock_btn = QtWidgets.QPushButton("收回至实验窗口")
        self.dock_btn.clicked.connect(self._request_dock)
        bar.addWidget(self.mirror_check)
        bar.addWidget(self.ontop_check)
        bar.addWidget(self.status_label, 1)
        bar.addWidget(self.fullscreen_btn)
        bar.addWidget(self.dock_btn)
        layout.addLayout(bar)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.canvas = _AprilTagPreviewCanvas(self)
        layout.addWidget(self.canvas, 1)

        QtGui.QShortcut(QtGui.QKeySequence("F11"), self, activated=self._toggle_fullscreen)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, activated=self._exit_fullscreen)

    def _toggle_on_top(self, checked: bool) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, checked)
        if was_visible:
            self.show()
            self.raise_()

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.fullscreen_btn.setText("全屏显示 (F11)")
        else:
            self.showFullScreen()
            self.fullscreen_btn.setText("退出全屏 (Esc)")

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.fullscreen_btn.setText("全屏显示 (F11)")

    def apply_handoff_state(self, geom: QtCore.QRect | None, *, fullscreen: bool = False, on_top: bool = False) -> None:
        self.ontop_check.setChecked(bool(on_top))
        if geom is not None and geom.isValid():
            self.setGeometry(geom)
        if fullscreen:
            self.showFullScreen()
            self.fullscreen_btn.setText("退出全屏 (Esc)")
        else:
            self.show()
            self.fullscreen_btn.setText("全屏显示 (F11)")
        self.raise_()
        self.activateWindow()

    def _request_dock(self) -> None:
        self._exit_fullscreen()
        self.hide()
        self.dock_requested.emit()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._exit_fullscreen()
        event.accept()
        self.dock_requested.emit()


class AprilTagExperimentDialog(QtWidgets.QDialog):
    """Studio dialog for AprilTag-validated IMU+RGB-D heading-correction experiments."""

    def __init__(self, owner, *, config_path: Path = DEFAULT_CONFIG_PATH, parent=None) -> None:
        qparent = (
            parent
            if isinstance(parent, QtWidgets.QWidget)
            else (owner if isinstance(owner, QtWidgets.QWidget) else None)
        )
        super().__init__(qparent)
        self.owner = owner
        self.config_path = Path(config_path)
        self.config = load_protocol_config(self.config_path)
        self.extrinsics_path = DEFAULT_EXTRINSICS_PATH
        self._detector = None
        self._detector_key = None
        self._monitor_timer = QtCore.QTimer(self)
        self._monitor_timer.setInterval(125)  # ~8 Hz live annotated camera preview + 4-Tag monitor
        self._monitor_timer.timeout.connect(self._poll_live_tags)
        self._imu_timer = QtCore.QTimer(self)
        self._imu_timer.setInterval(500)  # 2 Hz live IMU online / mode / battery monitor
        self._imu_timer.timeout.connect(self._refresh_imu_status)
        self._standalone_preview: AprilTagPreviewWindow | None = None
        self._preview_detached = False

        # Scripted / Hand-eye / Solo Full-Automation timers & state
        self._mode: str | None = None  # None | 'hand_eye' | 'trial' | 'auto_countdown'
        self._auto_stage: str | None = None  # None | 'calibrating' | 'post_calib_countdown' | 'recording_trial'
        self._auto_calib_dialog = None
        self._auto_countdown_end = 0.0
        self._last_calibration_report_path: str | None = None
        self._handoff_window_state: tuple[QtCore.QRect | None, bool, bool] | None = None
        self._script_steps: list[dict] = []
        self._script_index = -1
        self._script_step_end = 0.0
        self._script_started = 0.0
        self._script_total_s = 0.0
        self._hand_eye_end = 0.0
        self._hand_eye_parts: list[str] = []
        self._active_session_path: Path | None = None
        self._last_trial_path: Path | None = None
        self._bg_worker: _BackgroundWorker | None = None
        self._manual_cp_active = False

        self._script_timer = QtCore.QTimer(self)
        self._script_timer.setInterval(100)
        self._script_timer.timeout.connect(self._tick_script)

        self.setWindowTitle("AprilTag 融合验证实验 · 手眼标定与 5 分钟定点评估")
        self.resize(1360, 760)
        self._build_ui()
        self._sync_config_to_owner()
        self._refresh_extrinsics_display()
        self._refresh_imu_status()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(8)

        header = QtWidgets.QLabel(
            "独立光学基准验证（AprilTag 仅用于离线评估与中立位体检，绝不输入融合纠偏算法）。"
            "建议相机距离 1.2–1.6 m，使 80×80 mm 标签边长保持 ≥ 30 px。"
        )
        header.setWordWrap(True)
        root.addWidget(header)

        self.imu_status_bar = QtWidgets.QLabel("IMU 状态：正在检测绑定设备…")
        self.imu_status_bar.setWordWrap(True)
        self.imu_status_bar.setTextFormat(QtCore.Qt.TextFormat.RichText)
        root.addWidget(self.imu_status_bar)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_config_tab(), "1. 标签配置与实时可见性")
        self.tabs.addTab(self._build_hand_eye_tab(), "2. Stage 0 手眼标定 (Tag↔IMU)")
        self.tabs.addTab(self._build_trial_tab(), "3. 5分钟定点录制与离线评估")
        self.main_splitter.addWidget(self.tabs)

        # Persistent right-side live camera preview panel (visible across ALL 3 tabs!)
        self.preview_panel = self._build_preview_panel()
        self.main_splitter.addWidget(self.preview_panel)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setSizes([760, 560])
        root.addWidget(self.main_splitter, 1)

        self.status_bar = QtWidgets.QLabel("就绪：先完成一次 Stage 0 手眼标定，再做双臂一体标定，最后运行 5 分钟定点评估。")
        self.status_bar.setWordWrap(True)
        root.addWidget(self.status_bar)

    def _build_preview_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QGroupBox("实时相机预览 · AprilTag 检出与姿态核验")
        panel.setMinimumWidth(380)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        self.live_monitor_check = QtWidgets.QCheckBox("开启实时预览与检测")
        self.live_monitor_check.setChecked(True)
        self.live_monitor_check.toggled.connect(self._toggle_live_monitor)
        bar.addWidget(self.live_monitor_check)

        self.mirror_preview_check = QtWidgets.QCheckBox("镜像显示")
        self.mirror_preview_check.setChecked(True)
        self.mirror_preview_check.toggled.connect(self._sync_mirror_to_standalone)
        bar.addWidget(self.mirror_preview_check)
        bar.addStretch(1)

        self.popout_preview_btn = QtWidgets.QPushButton("独立窗口预览")
        self.popout_preview_btn.setToolTip("将实时 AprilTag 相机预览弹出为可最大化/拖至副屏的独立窗口")
        self.popout_preview_btn.clicked.connect(self._toggle_standalone_preview)
        bar.addWidget(self.popout_preview_btn)
        layout.addLayout(bar)

        self.preview_canvas = _AprilTagPreviewCanvas(panel)
        layout.addWidget(self.preview_canvas, 1)

        self.preview_hud_label = QtWidgets.QLabel("实时 4-Tag 状态：等待 Orbbec 相机图像…")
        self.preview_hud_label.setWordWrap(True)
        layout.addWidget(self.preview_hud_label)
        return panel

    # ── Tab 1: Configurable Tag Mapping & Live Monitor ────────────────────────
    def _build_config_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("检测器："))
        self.detector_combo = QtWidgets.QComboBox()
        self.detector_combo.addItem("AprilTag3 (pupil-apriltags · 推荐)", "apriltag3")
        self.detector_combo.addItem("OpenCV ArUco (tag36h11)", "opencv")
        cur_det = self.config.get("apriltag", {}).get("detector", "apriltag3")
        idx = self.detector_combo.findData(cur_det)
        if idx >= 0:
            self.detector_combo.setCurrentIndex(idx)
        top.addWidget(self.detector_combo)
        top.addStretch(1)

        save_btn = QtWidgets.QPushButton("保存配置")
        save_btn.clicked.connect(self._on_save_config)
        reset_btn = QtWidgets.QPushButton("恢复默认 (23/20/22/21 · 80mm)")
        reset_btn.clicked.connect(self._on_reset_defaults)
        top.addWidget(save_btn)
        top.addWidget(reset_btn)
        layout.addLayout(top)

        self.mapping_table = QtWidgets.QTableWidget(len(PART_ORDER), 6)
        self.mapping_table.setHorizontalHeaderLabels(
            ["身体部位", "绑定 IMU", "Tag ID", "黑框尺寸 (mm)", "Tag↔IMU 标定状态", "实时可见性"]
        )
        self.mapping_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.mapping_table.verticalHeader().setVisible(False)
        self.mapping_table.setMinimumHeight(210)

        tag_cfg = self.config.get("apriltag", {})
        part_map = tag_cfg.get("part_to_tag_id", DEFAULT_PART_TO_TAG)
        size_map = tag_cfg.get("tag_sizes_mm", {})
        default_size = float(tag_cfg.get("default_size_mm", 80.0))

        self._id_spins: dict[str, QtWidgets.QSpinBox] = {}
        self._size_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self._imu_labels: dict[str, QtWidgets.QTableWidgetItem] = {}
        self._ext_labels: dict[str, QtWidgets.QTableWidgetItem] = {}
        self._vis_labels: dict[str, QtWidgets.QTableWidgetItem] = {}

        assignments = getattr(getattr(self.owner, "engine", None), "assignments", {}) or {}
        for row, part in enumerate(PART_ORDER):
            part_item = QtWidgets.QTableWidgetItem(f"{PART_LABELS[part]} ({part})")
            part_item.setFlags(part_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.mapping_table.setItem(row, 0, part_item)

            imu_item = QtWidgets.QTableWidgetItem(str(assignments.get(part) or "未绑定"))
            imu_item.setFlags(imu_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.mapping_table.setItem(row, 1, imu_item)
            self._imu_labels[part] = imu_item

            tid = int(part_map.get(part, DEFAULT_PART_TO_TAG[part]))
            spin_id = QtWidgets.QSpinBox()
            spin_id.setRange(0, 586)
            spin_id.setValue(tid)
            spin_id.valueChanged.connect(self._sync_config_to_owner)
            self.mapping_table.setCellWidget(row, 2, spin_id)
            self._id_spins[part] = spin_id

            size_val = float(size_map.get(str(tid), size_map.get(tid, default_size)))
            spin_size = QtWidgets.QDoubleSpinBox()
            spin_size.setRange(10.0, 500.0)
            spin_size.setDecimals(1)
            spin_size.setSingleStep(1.0)
            spin_size.setValue(size_val)
            spin_size.valueChanged.connect(self._sync_config_to_owner)
            self.mapping_table.setCellWidget(row, 3, spin_size)
            self._size_spins[part] = spin_size

            ext_item = QtWidgets.QTableWidgetItem("未标定")
            ext_item.setFlags(ext_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.mapping_table.setItem(row, 4, ext_item)
            self._ext_labels[part] = ext_item

            vis_item = QtWidgets.QTableWidgetItem("监测未开启")
            vis_item.setFlags(vis_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.mapping_table.setItem(row, 5, vis_item)
            self._vis_labels[part] = vis_item

        layout.addWidget(self.mapping_table)

        note = QtWidgets.QLabel(
            "说明：\n"
            "• 默认映射：左上臂=23，右上臂=20，左前臂=22，右前臂=21，黑框 80.0 mm（不含白边），可随时修改并保存。\n"
            "• 在“双臂一体标定”的 neutral 静止窗口中，程序会自动读取此处配置同步提取 AprilTag 中立位基准，绝不干扰原有穿戴或融合算法。\n"
            "• 绿灯 = 边长≥24 px 且重投影≤1.5 px 且无平面双解；黄灯 = 检出但质量弱或双解；红灯 = 未检出。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    # ── Tab 2: Stage 0 Independent Hand-Eye Calibration ───────────────────────
    def _build_hand_eye_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        guide = QtWidgets.QLabel(
            "【Stage 0 独立硬件手眼标定（AX = XB）】\n"
            "1. 启动 Orbbec 相机并确保待标定 IMU 在线（可单独手持单个 IMU+Tag，或穿戴后面向相机）。\n"
            "2. 点击“开始手眼标定采集”，在 15 秒内始终让 Tag 朝向相机（无自遮挡），缓慢做两个不共线方向的小幅转动"
            "（先俯仰 ±30°，再左右摆动/滚转 ±30°）。\n"
            "3. 系统自动计算连续刚体旋转 R_ST（消除手工粘贴偏角）、最近 90° 离散映射供核验，并保存长期复用（不撕标签无需重标）。"
        )
        guide.setWordWrap(True)
        layout.addWidget(guide)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("标定范围："))
        self.he_scope = QtWidgets.QComboBox()
        self.he_scope.addItem("全部已绑定部位（4 枚同时）", "all")
        for part in PART_ORDER:
            self.he_scope.addItem(f"仅 {PART_LABELS[part]}", part)
        row.addWidget(self.he_scope)

        row.addWidget(QtWidgets.QLabel("采集时长："))
        self.he_duration = QtWidgets.QSpinBox()
        self.he_duration.setRange(8, 45)
        self.he_duration.setValue(15)
        self.he_duration.setSuffix(" 秒")
        row.addWidget(self.he_duration)

        self.he_start_btn = QtWidgets.QPushButton("开始手眼标定采集")
        self.he_start_btn.clicked.connect(self._start_hand_eye_capture)
        self.he_stop_btn = QtWidgets.QPushButton("提前结束并解算")
        self.he_stop_btn.setEnabled(False)
        self.he_stop_btn.clicked.connect(self._finish_hand_eye_capture)
        row.addWidget(self.he_start_btn)
        row.addWidget(self.he_stop_btn)
        layout.addLayout(row)

        # Manual 90-degree fallback group
        manual_box = QtWidgets.QGroupBox("备用：手动 90° 离散轴映射（仅在无法做手眼采集时临时使用）")
        manual_grid = QtWidgets.QGridLayout(manual_box)
        manual_grid.addWidget(QtWidgets.QLabel("部位"), 0, 0)
        manual_grid.addWidget(QtWidgets.QLabel("Tag +X 对应 IMU 轴"), 0, 1)
        manual_grid.addWidget(QtWidgets.QLabel("Tag +Y 对应 IMU 轴"), 0, 2)
        manual_grid.addWidget(QtWidgets.QLabel("Tag +Z 对应 IMU 轴"), 0, 3)
        self._manual_combos: dict[str, tuple[QtWidgets.QComboBox, QtWidgets.QComboBox, QtWidgets.QComboBox]] = {}
        for r, part in enumerate(PART_ORDER, start=1):
            manual_grid.addWidget(QtWidgets.QLabel(PART_LABELS[part]), r, 0)
            combos = []
            for c, default_axis in enumerate(("+X", "+Y", "+Z"), start=1):
                cb = QtWidgets.QComboBox()
                cb.addItems(AXIS_CHOICES)
                cb.setCurrentText(default_axis)
                manual_grid.addWidget(cb, r, c)
                combos.append(cb)
            self._manual_combos[part] = tuple(combos)  # type: ignore[assignment]
        apply_manual_btn = QtWidgets.QPushButton("保存手动 90° 映射为外参")
        apply_manual_btn.clicked.connect(self._apply_manual_mapping)
        manual_grid.addWidget(apply_manual_btn, len(PART_ORDER) + 1, 0, 1, 4)
        layout.addWidget(manual_box)

        self.he_log = QtWidgets.QPlainTextEdit()
        self.he_log.setReadOnly(True)
        self.he_log.setPlaceholderText("手眼标定解算结果与残差报告将显示在此处…")
        layout.addWidget(self.he_log, 1)
        return page

    # ── Tab 3: 5-Minute Periodic-Checkpoint Recorder & Offline Evaluator ─────
    def _build_trial_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        meta_grid = QtWidgets.QGridLayout()
        meta_grid.addWidget(QtWidgets.QLabel("数据集："), 0, 0)
        self.dataset_combo = QtWidgets.QComboBox()
        self.dataset_combo.addItem("dev（开发调试）", "dev")
        self.dataset_combo.addItem("eval（正式评估）", "eval")
        meta_grid.addWidget(self.dataset_combo, 0, 1)

        meta_grid.addWidget(QtWidgets.QLabel("受试者："), 0, 2)
        self.subject_edit = QtWidgets.QLineEdit("P01")
        meta_grid.addWidget(self.subject_edit, 0, 3)

        meta_grid.addWidget(QtWidgets.QLabel("穿戴会话："), 0, 4)
        self.session_edit = QtWidgets.QLineEdit("session_01")
        meta_grid.addWidget(self.session_edit, 0, 5)

        meta_grid.addWidget(QtWidgets.QLabel("试次："), 1, 0)
        self.trial_edit = QtWidgets.QLineEdit("trial_01")
        meta_grid.addWidget(self.trial_edit, 1, 1)

        meta_grid.addWidget(QtWidgets.QLabel("相机距离 (m)："), 1, 2)
        self.distance_spin = QtWidgets.QDoubleSpinBox()
        self.distance_spin.setRange(0.5, 4.0)
        self.distance_spin.setSingleStep(0.1)
        self.distance_spin.setValue(1.4)
        meta_grid.addWidget(self.distance_spin, 1, 3)

        self.lightweight_check = QtWidgets.QCheckBox("轻量录制（跳过逐帧深度 .npy，JPEG 92，推荐）")
        self.lightweight_check.setChecked(True)
        self.lightweight_check.setToolTip(
            "保留完整的 vision.jsonl（含 3D 坐标/置信度/深度支持度/骨长）、imu.csv、runtime_pose.jsonl 与 RGB 帧，"
            "5 分钟录制仅约 600 MB，避免写 15 GB 深度文件导致丢帧。"
        )
        meta_grid.addWidget(self.lightweight_check, 1, 4, 1, 2)
        layout.addLayout(meta_grid)

        # Configurable data storage root (defaults to mounted Data drive when available)
        root_row = QtWidgets.QHBoxLayout()
        root_row.addWidget(QtWidgets.QLabel("数据保存根目录："))
        self.data_root_edit = QtWidgets.QLineEdit(str(resolve_data_root(self.config)))
        self.data_root_edit.editingFinished.connect(self._on_data_root_changed)
        root_browse_btn = QtWidgets.QPushButton("选择目录…")
        root_browse_btn.clicked.connect(self._browse_data_root)
        self.disk_space_label = QtWidgets.QLabel(format_free_space(resolve_data_root(self.config)))
        root_row.addWidget(self.data_root_edit, 1)
        root_row.addWidget(root_browse_btn)
        root_row.addWidget(self.disk_space_label)
        layout.addLayout(root_row)

        # Solo hands-free full automation box
        auto_box = QtWidgets.QGroupBox("单人全自动实验流水线（一键完成：双臂标定 → 自动切 RGB-D ＋ 双人体对比 → 倒计时 → 5分钟定点录制）")
        auto_layout = QtWidgets.QVBoxLayout(auto_box)
        auto_opts = QtWidgets.QHBoxLayout()
        auto_opts.addWidget(QtWidgets.QLabel("标定通过后倒计时："))
        self.auto_delay_spin = QtWidgets.QSpinBox()
        self.auto_delay_spin.setRange(3, 30)
        self.auto_delay_spin.setValue(8)
        self.auto_delay_spin.setSuffix(" 秒")
        auto_opts.addWidget(self.auto_delay_spin)

        self.auto_popout_check = QtWidgets.QCheckBox("副屏大窗无缝切屏（标定大窗 → 预览大窗）")
        self.auto_popout_check.setChecked(True)
        self.auto_popout_check.setToolTip(
            "标定开始时自动弹出标定动作独立大窗；全部通过后自动关闭标定大窗并在同一屏幕位置无缝接力弹出 AprilTag 实时预览大窗。"
        )
        auto_opts.addWidget(self.auto_popout_check)

        self.auto_eval_check = QtWidgets.QCheckBox("录完自动评估出图")
        self.auto_eval_check.setChecked(True)
        auto_opts.addWidget(self.auto_eval_check)
        auto_opts.addStretch(1)
        auto_layout.addLayout(auto_opts)

        auto_btns = QtWidgets.QHBoxLayout()
        self.full_auto_btn = QtWidgets.QPushButton("一键全自动单人实验（标定 → RGB-D 融合 → 双人体对比 → 5分钟定点录制）")
        self.full_auto_btn.setToolTip(
            "自动将双臂切至陀螺＋加计并启动双臂一体标定；仅当四部位穿戴与相机全部通过时，"
            "自动应用、切至陀螺＋加计＋RGB-D、开启双人体实时对比，倒计时后自动开始 5 分钟定点录制。"
        )
        self.full_auto_btn.clicked.connect(self.start_full_auto_experiment)
        self.cancel_auto_btn = QtWidgets.QPushButton("取消自动流程")
        self.cancel_auto_btn.setEnabled(False)
        self.cancel_auto_btn.clicked.connect(self.cancel_full_auto_experiment)
        auto_btns.addWidget(self.full_auto_btn, 1)
        auto_btns.addWidget(self.cancel_auto_btn)
        auto_layout.addLayout(auto_btns)
        layout.addWidget(auto_box)

        # Prompt banner + progress bar
        self.phase_banner = QtWidgets.QLabel("准备开始 5 分钟定点校验实验（每 1 分钟一次 4-Tag 可见静态校验）")
        font = self.phase_banner.font()
        font.setPointSize(13)
        font.setBold(True)
        self.phase_banner.setFont(font)
        self.phase_banner.setWordWrap(True)
        self.phase_banner.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.phase_banner.setMinimumHeight(56)
        layout.addWidget(self.phase_banner)

        self.trial_progress = QtWidgets.QProgressBar()
        self.trial_progress.setRange(0, 1000)
        self.trial_progress.setValue(0)
        layout.addWidget(self.trial_progress)

        self.live_tag_strip = QtWidgets.QLabel("实时 4-Tag 状态：开启页签1的可见性监测可同步显示")
        self.live_tag_strip.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.live_tag_strip)

        ctrl = QtWidgets.QHBoxLayout()
        self.start_trial_btn = QtWidgets.QPushButton("开始 5 分钟定点校验录制")
        self.start_trial_btn.clicked.connect(self._start_scripted_trial)
        self.stop_trial_btn = QtWidgets.QPushButton("结束当前实验录制")
        self.stop_trial_btn.setEnabled(False)
        self.stop_trial_btn.clicked.connect(self._stop_scripted_trial)
        ctrl.addWidget(self.start_trial_btn)
        ctrl.addWidget(self.stop_trial_btn)
        layout.addLayout(ctrl)

        markers = QtWidgets.QHBoxLayout()
        self.btn_mark_cp = QtWidgets.QPushButton("手动打点：开始定点校验 (CP)")
        self.btn_mark_cp.setEnabled(False)
        self.btn_mark_cp.clicked.connect(self._toggle_manual_checkpoint)
        self.btn_mark_occ_s = QtWidgets.QPushButton("打点：遮挡开始")
        self.btn_mark_occ_s.setEnabled(False)
        self.btn_mark_occ_s.clicked.connect(lambda: self._emit_marker("occlusion_start", "手动标记遮挡开始"))
        self.btn_mark_occ_e = QtWidgets.QPushButton("打点：遮挡结束")
        self.btn_mark_occ_e.setEnabled(False)
        self.btn_mark_occ_e.clicked.connect(lambda: self._emit_marker("occlusion_end", "手动标记遮挡结束"))
        self.btn_mark_vert = QtWidgets.QPushButton("打点：近竖直保持")
        self.btn_mark_vert.setEnabled(False)
        self.btn_mark_vert.clicked.connect(lambda: self._emit_marker("near_vertical_start", "手动标记近竖直"))
        for b in (self.btn_mark_cp, self.btn_mark_occ_s, self.btn_mark_occ_e, self.btn_mark_vert):
            markers.addWidget(b)
        layout.addLayout(markers)

        # Offline evaluation launcher
        eval_row = QtWidgets.QHBoxLayout()
        self.eval_path_edit = QtWidgets.QLineEdit()
        self.eval_path_edit.setPlaceholderText("选择或自动填入待评估的录制目录…")
        browse_btn = QtWidgets.QPushButton("选择目录…")
        browse_btn.clicked.connect(self._browse_eval_dir)
        self.run_eval_btn = QtWidgets.QPushButton("一键运行离线四路对比 + 出图")
        self.run_eval_btn.clicked.connect(self._run_offline_eval)
        eval_row.addWidget(self.eval_path_edit, 1)
        eval_row.addWidget(browse_btn)
        eval_row.addWidget(self.run_eval_btn)
        layout.addLayout(eval_row)

        self.eval_log = QtWidgets.QPlainTextEdit()
        self.eval_log.setReadOnly(True)
        self.eval_log.setPlaceholderText("实验打点记录与离线四路对比摘要将显示在此处…")
        layout.addWidget(self.eval_log, 1)
        return page

    # ── Config helpers ────────────────────────────────────────────────────────
    def current_data_root(self) -> Path:
        text = self.data_root_edit.text().strip() if hasattr(self, "data_root_edit") else ""
        if text:
            p = Path(text)
            return p if p.is_absolute() else (REPO_ROOT / p)
        return resolve_data_root(self.config)

    def _on_data_root_changed(self) -> None:
        root = self.current_data_root()
        self.disk_space_label.setText(format_free_space(root))
        self.config.setdefault("recording", {})["data_root"] = str(root)
        try:
            save_protocol_config(self.config, self.config_path)
        except Exception:
            pass

    def _browse_data_root(self) -> None:
        cur = self.current_data_root()
        start = str(cur if cur.exists() else cur.parent)
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "选择实验数据保存根目录", start)
        if chosen:
            self.data_root_edit.setText(chosen)
            self._on_data_root_changed()
            self.status_bar.setText(f"数据保存根目录已切换至：{chosen}（{format_free_space(Path(chosen))}）")

    def current_apriltag_config(self) -> dict:
        part_to_tag = {part: int(self._id_spins[part].value()) for part in PART_ORDER}
        tag_sizes = {str(part_to_tag[part]): float(self._size_spins[part].value()) for part in PART_ORDER}
        return {
            "family": "tag36h11",
            "detector": str(self.detector_combo.currentData()),
            "quad_decimate": 1.0,
            "decode_sharpening": 0.25,
            "default_size_mm": 80.0,
            "part_to_tag_id": part_to_tag,
            "tag_sizes_mm": tag_sizes,
        }

    def _sync_config_to_owner(self) -> None:
        cfg = self.current_apriltag_config()
        self.config.setdefault("apriltag", {}).update(cfg)
        self.owner.apriltag_experiment_config = deepcopy(cfg)
        self._refresh_imu_status()

    def _refresh_imu_status(self) -> None:
        """Refresh real-time IMU online/offline, battery, and mode status across all tabs."""
        engine = getattr(self.owner, "engine", None)
        assignments = (getattr(engine, "assignments", None) or {}) if engine is not None else {}
        modes = (getattr(engine, "algorithm_modes", None) or {}) if engine is not None else {}
        packets = (getattr(engine, "packets", None) or {}) if engine is not None else {}
        is_live_fn = getattr(engine, "is_live", None)
        mode_labels = {
            "gyro_rgbd": "RGB-D融合",
            "gyro_tilt": "陀螺+加计",
            "gyro_only": "纯陀螺",
            "vendor_rpy": "厂商RPY",
        }
        online_count = 0
        bound_count = 0
        html_parts = []
        for part in PART_ORDER:
            device_id = str(assignments.get(part) or "").strip()
            item = self._imu_labels.get(part)
            if not device_id:
                if item is not None:
                    item.setText("未绑定")
                    item.setForeground(QtGui.QColor("#94a3b8"))
                html_parts.append(f"<span style='color:#94a3b8'>{PART_LABELS[part]}: 未绑定</span>")
                continue
            bound_count += 1
            live = bool(is_live_fn(device_id, max_age=2.0)) if callable(is_live_fn) else False
            mode_text = mode_labels.get(str(modes.get(part, "")), str(modes.get(part, "")))
            pkt = packets.get(device_id)
            batt = getattr(pkt, "battery_v", None) if pkt is not None else None
            batt_text = f" {batt:.2f}V" if isinstance(batt, (int, float)) and batt > 0 else ""
            if live:
                online_count += 1
                detail = f"● {device_id} 在线{batt_text}" + (f" · {mode_text}" if mode_text else "")
                if item is not None:
                    item.setText(detail)
                    item.setForeground(QtGui.QColor("#22c55e"))
                html_parts.append(
                    f"<span style='color:#22c55e;font-weight:600'>{PART_LABELS[part]}[{device_id}]: ●在线{batt_text}"
                    + (f"({mode_text})" if mode_text else "")
                    + "</span>"
                )
            else:
                detail = f"○ {device_id} 离线（未开启/未收包）"
                if item is not None:
                    item.setText(detail)
                    item.setForeground(QtGui.QColor("#ef4444"))
                html_parts.append(
                    f"<span style='color:#ef4444;font-weight:600'>{PART_LABELS[part]}[{device_id}]: ○离线</span>"
                )

        summary_color = "#22c55e" if online_count == len(PART_ORDER) else ("#f59e0b" if online_count > 0 else "#ef4444")
        if hasattr(self, "imu_status_bar"):
            self.imu_status_bar.setText(
                f"<span style='color:{summary_color};font-weight:700'>IMU 在线 ({online_count}/{len(PART_ORDER)}，已绑定 {bound_count})：</span>"
                + " &nbsp;|&nbsp; ".join(html_parts)
            )

    def _on_save_config(self) -> None:
        cfg = self.current_apriltag_config()
        if len(set(cfg["part_to_tag_id"].values())) != len(PART_ORDER):
            QtWidgets.QMessageBox.warning(self, "配置重复", "四个部位的 Tag ID 不能重复。")
            return
        self._sync_config_to_owner()
        save_protocol_config(self.config, self.config_path)
        self.status_bar.setText(f"已保存 AprilTag 配置至 {self.config_path}")

    def _on_reset_defaults(self) -> None:
        for part, tid in DEFAULT_PART_TO_TAG.items():
            self._id_spins[part].setValue(tid)
            self._size_spins[part].setValue(80.0)
        idx = self.detector_combo.findData("apriltag3")
        if idx >= 0:
            self.detector_combo.setCurrentIndex(idx)
        self._sync_config_to_owner()
        self.status_bar.setText("已恢复默认映射（左上臂 23 / 右上臂 20 / 左前臂 22 / 右前臂 21 · 80.0 mm）")

    def _refresh_extrinsics_display(self) -> None:
        data = {}
        if self.extrinsics_path.is_file():
            try:
                data = json.loads(self.extrinsics_path.read_text(encoding="utf-8")).get("parts", {})
            except Exception:
                data = {}
        for part in PART_ORDER:
            entry = data.get(part)
            item = self._ext_labels[part]
            if not entry:
                item.setText("未标定（可用中立位锚定）")
                continue
            mapping = "/".join(entry.get("nearest_axis_mapping", []))
            if entry.get("accepted"):
                mis = entry.get("gluing_misalignment_deg", 0.0)
                res = entry.get("median_residual_deg", 0.0)
                item.setText(f"已标定 ({mapping}) 粘歪 {mis:.1f}° / 残差 {res:.2f}°")
                item.setForeground(QtGui.QColor("#22c55e"))
            else:
                item.setText(f"未通过：{entry.get('reason', '')}")
                item.setForeground(QtGui.QColor("#f59e0b"))

    # ── Live 4-Tag Visibility Monitor & Detachable Camera Preview ─────────────
    def _sync_mirror_to_standalone(self, checked: bool) -> None:
        if self._standalone_preview is not None:
            self._standalone_preview.mirror_check.blockSignals(True)
            self._standalone_preview.mirror_check.setChecked(checked)
            self._standalone_preview.mirror_check.blockSignals(False)

    def _sync_mirror_from_standalone(self, checked: bool) -> None:
        self.mirror_preview_check.blockSignals(True)
        self.mirror_preview_check.setChecked(checked)
        self.mirror_preview_check.blockSignals(False)

    def _toggle_standalone_preview(self) -> None:
        if self._preview_detached and self._standalone_preview is not None:
            self._standalone_preview.hide()
            self._on_standalone_docked()
            return
        if self._standalone_preview is None:
            self._standalone_preview = AprilTagPreviewWindow(self)
            self._standalone_preview.mirror_check.setChecked(self.mirror_preview_check.isChecked())
            self._standalone_preview.mirror_check.toggled.connect(self._sync_mirror_from_standalone)
            self._standalone_preview.dock_requested.connect(self._on_standalone_docked)
        self._preview_detached = True
        self.preview_canvas.set_image(None, "实时相机预览已在独立窗口显示\n点击「收回内嵌预览」或关闭独立窗口即可恢复")
        self.popout_preview_btn.setText("收回内嵌预览")
        if not self.live_monitor_check.isChecked():
            self.live_monitor_check.setChecked(True)
        self._standalone_preview.show()
        self._standalone_preview.raise_()
        self._standalone_preview.activateWindow()
        self._update_monitor_timer()

    def _on_standalone_docked(self) -> None:
        self._preview_detached = False
        self.popout_preview_btn.setText("独立窗口预览")
        self._update_monitor_timer()

    def _update_monitor_timer(self) -> None:
        visible = self.isVisible() or (self._standalone_preview is not None and self._standalone_preview.isVisible())
        if self.live_monitor_check.isChecked() and visible:
            if not self._monitor_timer.isActive():
                self._monitor_timer.start()
        else:
            self._monitor_timer.stop()
            if not visible:
                self._close_detector()

    def _toggle_live_monitor(self, enabled: bool) -> None:
        if enabled:
            self._update_monitor_timer()
            self._poll_live_tags()
        else:
            self._monitor_timer.stop()
            self._close_detector()
            for part in PART_ORDER:
                self._vis_labels[part].setText("预览已暂停")
                self._vis_labels[part].setForeground(QtGui.QBrush())
            msg = "实时预览与 4-Tag 检测已暂停"
            self.live_tag_strip.setText(msg)
            self.preview_hud_label.setText(msg)
            self.preview_canvas.set_image(None, msg)
            if self._standalone_preview is not None:
                self._standalone_preview.canvas.set_image(None, msg)
                self._standalone_preview.status_label.setText(msg)

    def _close_detector(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None
            self._detector_key = None

    def _set_preview_image(self, image: QtGui.QImage | None, status_text: str, placeholder: str | None = None) -> None:
        self.live_tag_strip.setText(status_text)
        self.preview_hud_label.setText(status_text)
        if self._preview_detached and self._standalone_preview is not None and self._standalone_preview.isVisible():
            self._standalone_preview.canvas.set_image(image, placeholder)
            self._standalone_preview.status_label.setText(status_text)
        else:
            self.preview_canvas.set_image(image, placeholder)

    def _poll_live_tags(self) -> None:
        obs = getattr(self.owner, "last_rgbd_observation", None)
        if obs is None or getattr(obs, "frame_rgb", None) is None:
            self._set_preview_image(
                None,
                "实时 4-Tag 状态：等待 Orbbec 相机图像…",
                "等待 Orbbec 相机图像…\n请先在主界面点击「启动相机」",
            )
            return
        rgb = obs.frame_rgb
        calib = getattr(obs, "calibration", None)
        cfg = self.current_apriltag_config()
        found: dict[int, dict] = {}
        k = d = None
        if calib is not None:
            _ensure_eval_path()
            from apriltag_ref import camera_model, create_detector, detect_tags_in_frame

            det_key = cfg["detector"]
            if self._detector is None or self._detector_key != det_key:
                self._close_detector()
                self._detector = create_detector(det_key)
                self._detector_key = det_key
            try:
                k, d = camera_model(calib, rgb.shape)
                sizes = {int(tid): float(val) for tid, val in cfg["tag_sizes_mm"].items()}
                found = detect_tags_in_frame(rgb, self._detector, k, d, sizes)
            except Exception as exc:
                qimg = annotate_apriltag_qimage(
                    rgb, {}, cfg, mirror=self.mirror_preview_check.isChecked(), banner_text=f"检测异常: {exc}"
                )
                self._set_preview_image(qimg, f"AprilTag 检测异常：{exc}")
                return

        strip_parts = []
        good_count = 0
        for part in PART_ORDER:
            tid = cfg["part_to_tag_id"][part]
            info = found.get(tid)
            item = self._vis_labels[part]
            if not info or not info.get("valid"):
                reason = info.get("reason", "未检出") if info else "未检出"
                item.setText(f"未检出 ({reason})")
                item.setForeground(QtGui.QColor("#ef4444"))
                strip_parts.append(f"{PART_LABELS[part]}[{tid}]: ✗")
            elif info.get("ambiguous") or info["min_edge_px"] < 24.0 or info["error_px"] > 1.5:
                tag_note = "双解" if info.get("ambiguous") else "偏弱"
                item.setText(f"{tag_note} {info['min_edge_px']:.0f}px / {info['error_px']:.2f}px")
                item.setForeground(QtGui.QColor("#f59e0b"))
                strip_parts.append(f"{PART_LABELS[part]}[{tid}]: ⚠{info['min_edge_px']:.0f}px")
            else:
                good_count += 1
                item.setText(f"清晰 {info['min_edge_px']:.0f}px / {info['error_px']:.2f}px")
                item.setForeground(QtGui.QColor("#22c55e"))
                strip_parts.append(f"{PART_LABELS[part]}[{tid}]: ✓{info['min_edge_px']:.0f}px")

        banner = ""
        progress_text = ""
        if self._mode == "trial":
            banner = self.phase_banner.text()
            if self._script_total_s > 0:
                el = max(0.0, min(self._script_total_s, time.monotonic() - self._script_started))
                em, es = divmod(int(el), 60)
                tm, ts = divmod(int(self._script_total_s), 60)
                progress_text = f"总进度 {em:02d}:{es:02d} / {tm:02d}:{ts:02d}"
        elif self._mode == "auto_countdown":
            banner = self.phase_banner.text()
            progress_text = "准备开始 5 分钟实验"
        elif self._mode == "hand_eye":
            banner = "Stage 0 手眼采集中 · 请小幅两轴转动"
        qimg = annotate_apriltag_qimage(
            rgb,
            found,
            cfg,
            k=k,
            d=d,
            mirror=self.mirror_preview_check.isChecked(),
            banner_text=banner,
            progress_text=progress_text,
        )
        status_text = f"实时 4-Tag 可见 ({good_count}/4 清晰)：" + "  |  ".join(strip_parts)
        self._set_preview_image(qimg, status_text)

    # ── Stage 0 Hand-Eye Capture ──────────────────────────────────────────────
    def _start_hand_eye_capture(self) -> None:
        if self.owner.session is not None or self._mode is not None:
            QtWidgets.QMessageBox.warning(self, "正在录制", "当前已有录制进行中，请先结束。")
            return
        self._sync_config_to_owner()
        scope = self.he_scope.currentData()
        self._hand_eye_parts = list(PART_ORDER) if scope == "all" else [str(scope)]
        session_dir = self.current_data_root() / "hand_eye" / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.owner._experiment_record_options = {
            "session_dir": str(session_dir),
            "save_depth_maps": False,
            "jpeg_quality": 92,
            "tail_trim_seconds": 0.0,
            "apriltag_config": self.current_apriltag_config(),
            "experiment_meta": {"stage": "hand_eye_stage0", "parts": self._hand_eye_parts},
        }
        try:
            ok = self.owner._start_session()
        finally:
            self.owner._experiment_record_options = None
        if not ok:
            self.status_bar.setText("无法启动手眼采集：请确认 Orbbec 相机已启动且预热完成。")
            return
        self._mode = "hand_eye"
        self._active_session_path = self.owner.session.path
        self._hand_eye_end = time.monotonic() + self.he_duration.value()
        self.he_start_btn.setEnabled(False)
        self.he_stop_btn.setEnabled(True)
        self.start_trial_btn.setEnabled(False)
        self.he_log.appendPlainText(f"开始 Stage 0 手眼采集（{self.he_duration.value()} 秒）：{self._active_session_path}")
        self._script_timer.start()

    def _finish_hand_eye_capture(self) -> None:
        if self._mode != "hand_eye":
            return
        self._script_timer.stop()
        self._mode = None
        session_path = self._active_session_path
        self.owner._stop_session(auto=True)
        self.he_stop_btn.setEnabled(False)
        self.he_start_btn.setEnabled(True)
        self.start_trial_btn.setEnabled(True)
        if session_path is None:
            return
        self.he_log.appendPlainText("采集结束，正在解算 AX=XB 手眼外参 R_ST…")
        cfg = self.current_apriltag_config()
        parts = list(self._hand_eye_parts)

        def job():
            _ensure_eval_path()
            from hand_eye_calib import calibrate_session_hand_eye, save_extrinsics

            bundle = calibrate_session_hand_eye(
                session_path,
                part_to_tag_id=cfg["part_to_tag_id"],
                tag_sizes_mm={int(k): float(v) for k, v in cfg["tag_sizes_mm"].items()},
                parts=parts,
                detector_name=cfg["detector"],
            )
            save_extrinsics(bundle, self.extrinsics_path, merge_existing=True)
            return bundle

        self._run_bg(job, self._on_hand_eye_done)

    def _on_hand_eye_done(self, bundle: dict) -> None:
        self._refresh_extrinsics_display()
        self.he_log.appendPlainText(f"解算完成并已保存至 {self.extrinsics_path}：")
        for part, data in bundle.get("parts", {}).items():
            self.he_log.appendPlainText(
                f"  • {PART_LABELS.get(part, part)} (Tag {data['tag_id']}, IMU {data['device_id']}): "
                f"{'通过' if data['accepted'] else '未通过'} | 近似轴={data['nearest_axis_mapping']} "
                f"(粘歪 {data['gluing_misalignment_deg']:.2f}°) | "
                f"残差={data['median_residual_deg']:.2f}°/P90 {data['p90_residual_deg']:.2f}° | {data['reason']}"
            )
        self.status_bar.setText("Stage 0 手眼外参已更新。")

    def _apply_manual_mapping(self) -> None:
        _ensure_eval_path()
        from hand_eye_calib import make_manual_extrinsics, save_extrinsics

        cfg = self.current_apriltag_config()
        assignments = getattr(getattr(self.owner, "engine", None), "assignments", {}) or {}
        axis_map = {
            part: tuple(cb.currentText() for cb in self._manual_combos[part])
            for part in PART_ORDER
        }
        try:
            bundle = make_manual_extrinsics(
                cfg["part_to_tag_id"],
                assignments,
                axis_map,
                tag_sizes_mm={int(k): float(v) for k, v in cfg["tag_sizes_mm"].items()},
            )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "轴映射无效", str(exc))
            return
        save_extrinsics(bundle, self.extrinsics_path, merge_existing=False)
        self._refresh_extrinsics_display()
        self.he_log.appendPlainText(f"已保存手动 90° 映射至 {self.extrinsics_path}")

    # ── Solo Full-Automation Pipeline (Calib -> RGB-D -> Dual-Avatar -> 8s -> 5min) ──
    def _disconnect_auto_calib(self) -> None:
        dlg = self._auto_calib_dialog
        self._auto_calib_dialog = None
        if dlg is None:
            return
        if hasattr(dlg, "_recording_parent_override"):
            dlg._recording_parent_override = None
        for sig_name, slot in (
            ("analysis_completed", self._on_auto_calib_completed),
            ("analysis_failed", self._on_auto_calib_failed),
        ):
            sig = getattr(dlg, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def _capture_window_state(self, win) -> tuple[QtCore.QRect | None, bool, bool] | None:
        if win is None or not win.isVisible():
            return None
        fs = bool(win.isFullScreen())
        ontop = bool(getattr(win, "ontop_check", None) and win.ontop_check.isChecked())
        geom = win.normalGeometry() if fs else win.geometry()
        return (QtCore.QRect(geom), fs, ontop)

    def _open_calib_guide_window_for_handoff(self, combined_dialog) -> None:
        if not self.auto_popout_check.isChecked():
            return
        # If AprilTag standalone preview is already positioned on a 2nd monitor, inherit its screen/geometry!
        if self._standalone_preview is not None and self._standalone_preview.isVisible():
            self._handoff_window_state = self._capture_window_state(self._standalone_preview)
            self._standalone_preview.hide()
            self._on_standalone_docked()
        pose_guide = getattr(combined_dialog, "pose_guide", None)
        if pose_guide is None or not hasattr(pose_guide, "toggle_standalone_window"):
            return
        guide_win = getattr(pose_guide, "standalone_window", None)
        if guide_win is None or not guide_win.isVisible():
            pose_guide.toggle_standalone_window()
            guide_win = getattr(pose_guide, "standalone_window", None)
        if guide_win is not None and self._handoff_window_state is not None:
            geom, fs, ontop = self._handoff_window_state
            guide_win.ontop_check.setChecked(ontop)
            if geom is not None and geom.isValid():
                guide_win.setGeometry(geom)
            if fs:
                guide_win.showFullScreen()
                guide_win.fullscreen_btn.setText("退出全屏 (Esc)")
            else:
                guide_win.show()
            guide_win.raise_()

    def _handoff_calib_guide_to_preview(self, combined_dialog) -> None:
        pose_guide = getattr(combined_dialog, "pose_guide", None)
        guide_win = getattr(pose_guide, "standalone_window", None) if pose_guide is not None else None
        if guide_win is not None and guide_win.isVisible():
            self._handoff_window_state = self._capture_window_state(guide_win)
            guide_win._exit_fullscreen()
            guide_win.hide()
            if hasattr(pose_guide, "_on_detached_closed"):
                pose_guide._on_detached_closed()
        if not self.auto_popout_check.isChecked():
            return
        if not self._preview_detached:
            self._toggle_standalone_preview()
        if self._standalone_preview is not None:
            if self._handoff_window_state is not None:
                geom, fs, ontop = self._handoff_window_state
                self._standalone_preview.apply_handoff_state(geom, fullscreen=fs, on_top=ontop)
            else:
                self._standalone_preview.show()
                self._standalone_preview.raise_()

    def arm_calibration_handoff(self, combined_dialog) -> None:
        """Arm automation from an already-started CombinedCalibrationDialog."""
        self._disconnect_auto_calib()
        self._auto_calib_dialog = combined_dialog
        self._auto_stage = "calibrating"
        combined_dialog.analysis_completed.connect(self._on_auto_calib_completed)
        combined_dialog.analysis_failed.connect(self._on_auto_calib_failed)
        self._open_calib_guide_window_for_handoff(combined_dialog)
        self.full_auto_btn.setEnabled(False)
        self.cancel_auto_btn.setEnabled(True)
        self.phase_banner.setText("【全自动流程 1/3】双臂一体标定进行中… 完成后若四部位全通过，将自动切 RGB-D ＋ 双人体对比")
        self.eval_log.appendPlainText("已接管双臂一体标定：等待标定动作与离线拟合全部通过…")

    def start_full_auto_experiment(self) -> None:
        """One-click solo workflow: ensure GYRO_TILT -> Combined Calibration -> RGB-D -> Dual Compare -> 8s -> 5min Trial."""
        if self.owner.session is not None or self._mode is not None or self._auto_stage is not None:
            QtWidgets.QMessageBox.warning(self, "流程进行中", "当前已有录制或自动流程正在运行，请先结束或取消。")
            return
        pose_err = self.owner._pose_change_error() if hasattr(self.owner, "_pose_change_error") else None
        if pose_err:
            QtWidgets.QMessageBox.warning(self, "无法启动自动流程", pose_err)
            return

        # Verify all 4 arm IMUs are bound & online
        engine = getattr(self.owner, "engine", None)
        assignments = (getattr(engine, "assignments", None) or {}) if engine is not None else {}
        is_live_fn = getattr(engine, "is_live", None)
        offline = [
            f"{PART_LABELS[p]}({assignments.get(p) or '未绑定'})"
            for p in PART_ORDER
            if not assignments.get(p) or (callable(is_live_fn) and not is_live_fn(assignments[p], max_age=2.0))
        ]
        if offline:
            QtWidgets.QMessageBox.warning(
                self,
                "IMU 未全部在线",
                "全自动双臂实验需要四个上肢 IMU 均已绑定且在线。\n当前异常：" + "、".join(offline),
            )
            return

        self._sync_config_to_owner()
        self.owner._show_combined_calibration()
        combined = getattr(self.owner, "_combined_calibration_dialog", None)
        if combined is None:
            self.status_bar.setText("无法打开双臂一体标定窗口（请确认已选择二维＋深度或 SAM 视觉源）。")
            return

        # Configure CombinedCalibrationDialog for deterministic bilateral IMU+Camera calibration
        idx_bi = combined.scope_combo.findData("bilateral")
        if idx_bi >= 0:
            combined.scope_combo.setCurrentIndex(idx_bi)
        idx_imu = combined.method.findData("imu")
        if idx_imu >= 0:
            combined.method.setCurrentIndex(idx_imu)
        combined.auto_analyze.setChecked(True)

        # Auto-switch arms to GYRO_TILT if currently in vendor_rpy / gyro_rgbd
        modes = getattr(engine, "algorithm_modes", {}) or {}
        if any(modes.get(p) != "gyro_tilt" for p in PART_ORDER):
            combined.enable_bilateral_gyro()
            modes = getattr(engine, "algorithm_modes", {}) or {}
            if any(modes.get(p) != "gyro_tilt" for p in PART_ORDER):
                self.status_bar.setText("自动切回陀螺＋加计失败，请检查标定窗口提示。")
                return

        combined.auto_experiment_checkbox.setChecked(True)
        combined._recording_parent_override = str(self.current_data_root() / "calibrations")
        self.arm_calibration_handoff(combined)
        combined.begin()
        if not combined.active:
            self.cancel_full_auto_experiment(reason="双臂一体标定未能启动，请查看标定窗口提示。")

    def _on_auto_calib_failed(self, reason: str) -> None:
        if self._auto_stage != "calibrating":
            return
        self.cancel_full_auto_experiment(reason=f"双臂联合标定分析失败：{reason}")

    def _on_auto_calib_completed(self, report: dict) -> None:
        if self._auto_stage != "calibrating":
            return
        combined = self._auto_calib_dialog
        self._disconnect_auto_calib()
        if combined is None:
            self.cancel_full_auto_experiment(reason="标定窗口已关闭")
            return

        ok, msg = combined.apply_all_passed_silent()
        if combined is not None and hasattr(combined, "_recording_parent_override"):
            combined._recording_parent_override = None
        if not ok:
            pose_guide = getattr(combined, "pose_guide", None)
            guide_win = getattr(pose_guide, "standalone_window", None) if pose_guide is not None else None
            if guide_win is not None and guide_win.isVisible():
                guide_win._exit_fullscreen()
                guide_win.hide()
                if hasattr(pose_guide, "_on_detached_closed"):
                    pose_guide._on_detached_closed()
            self.eval_log.appendPlainText(f"[自动流程中止] {msg}")
            self.cancel_full_auto_experiment(reason=f"标定未全部通过，已中止自动流程：{msg}")
            combined.show()
            combined.raise_()
            return

        # Record linked calibration report path
        if getattr(combined, "analysis_path", None) is not None:
            self._last_calibration_report_path = str(Path(combined.analysis_path) / "report.json")
        combined.auto_experiment_checkbox.setChecked(False)
        combined.hide()

        # Unfreeze fusion & switch main Studio window to Dual-Avatar Live Comparison
        if hasattr(self.owner, "freeze_fusion") and self.owner.freeze_fusion.isChecked():
            self.owner.freeze_fusion.setChecked(False)
        if hasattr(self.owner, "live_compare_checkbox") and self.owner.live_compare_checkbox.isEnabled():
            self.owner.live_compare_checkbox.setChecked(True)
        if hasattr(self.owner, "raise_"):
            self.owner.raise_()
        # Seamlessly hand off second-monitor large window from calibration guide -> AprilTag live preview
        self._handoff_calib_guide_to_preview(combined)

        delay_s = int(self.auto_delay_spin.value())
        self._auto_stage = "post_calib_countdown"
        self._mode = "auto_countdown"
        self._auto_countdown_end = time.monotonic() + delay_s
        self.eval_log.appendPlainText(
            f"[自动流程 2/3] {msg}；已开启双人体实时对比，{delay_s} 秒后自动开始 5 分钟定点校验录制！"
        )
        self.phase_banner.setText(f"【标定全通过】已切 RGB-D ＋ 双人体对比 · 倒计时 {delay_s:.1f} s 后自动开始 CP0 定点校验")
        self.status_bar.setText(f"标定全部通过！{delay_s} 秒后自动开始 5 分钟实验录制…")
        self._script_timer.start()

    def cancel_full_auto_experiment(self, *, reason: str = "用户取消了单人全自动流程") -> None:
        self._disconnect_auto_calib()
        prev_mode = self._mode
        self._auto_stage = None
        if prev_mode == "auto_countdown":
            self._script_timer.stop()
            self._mode = None
        elif prev_mode == "trial":
            self._stop_scripted_trial(auto=False)
        self.full_auto_btn.setEnabled(True)
        self.cancel_auto_btn.setEnabled(False)
        self.phase_banner.setText(reason)
        self.status_bar.setText(reason)

    # ── Stage 2: 5-Minute Scripted Checkpoint Trial ───────────────────────────
    def _start_scripted_trial(self) -> None:
        if self.owner.session is not None or self._mode not in (None, "auto_countdown"):
            QtWidgets.QMessageBox.warning(self, "正在录制", "当前已有录制进行中，请先结束。")
            return
        self._sync_config_to_owner()
        dataset = str(self.dataset_combo.currentData())
        subject = self.subject_edit.text().strip() or "P01"
        sess_name = self.session_edit.text().strip() or "session_01"
        trial_name = self.trial_edit.text().strip() or "trial_01"
        base_dir = self.current_data_root() / dataset / subject / sess_name / trial_name
        if base_dir.exists():
            base_dir = base_dir.with_name(f"{trial_name}_{datetime.now().strftime('%H%M%S')}")

        exp_meta = {
            "dataset": dataset,
            "subject": subject,
            "session": sess_name,
            "trial": trial_name,
            "camera_distance_m": float(self.distance_spin.value()),
            "protocol": "5min_periodic_checkpoints_v1",
            "solo_auto_pipeline": self._auto_stage is not None,
        }
        if self._last_calibration_report_path:
            exp_meta["calibration_report_path"] = self._last_calibration_report_path

        self.owner._experiment_record_options = {
            "session_dir": str(base_dir),
            "save_depth_maps": not self.lightweight_check.isChecked(),
            "jpeg_quality": 92 if self.lightweight_check.isChecked() else 85,
            "tail_trim_seconds": 0.0,
            "apriltag_config": self.current_apriltag_config(),
            "experiment_meta": exp_meta,
        }
        try:
            ok = self.owner._start_session()
        finally:
            self.owner._experiment_record_options = None
        if not ok:
            self._auto_stage = None
            self._mode = None
            self.full_auto_btn.setEnabled(True)
            self.cancel_auto_btn.setEnabled(False)
            self.status_bar.setText("无法启动实验录制：请确认 Orbbec 相机和视觉观测已启动。")
            return

        if self._auto_stage is not None:
            self._auto_stage = "recording_trial"
        self._mode = "trial"
        self._active_session_path = self.owner.session.path
        self._script_steps = list(self.config.get("protocol_5min_checkpoints") or [])
        self._script_total_s = float(sum(float(s.get("duration_s", 0)) for s in self._script_steps))
        self._script_started = time.monotonic()
        self._script_index = -1
        self._manual_cp_active = False
        if self._standalone_preview is not None:
            self._standalone_preview.progress_bar.setVisible(True)
            self._standalone_preview.progress_bar.setValue(0)

        self.start_trial_btn.setEnabled(False)
        self.stop_trial_btn.setEnabled(True)
        self.he_start_btn.setEnabled(False)
        self.full_auto_btn.setEnabled(False)
        for b in (self.btn_mark_cp, self.btn_mark_occ_s, self.btn_mark_occ_e, self.btn_mark_vert):
            b.setEnabled(True)
        self.eval_log.appendPlainText(f"开始 5 分钟定点校验录制：{self._active_session_path}")
        if self._script_steps:
            self._advance_script_step()
        else:
            self.phase_banner.setText("自由录制中：请使用下方手动打点按钮标记定点校验与遮挡区间")
        self._script_timer.start()

    def _advance_script_step(self) -> None:
        # Close previous step marker if needed
        if 0 <= self._script_index < len(self._script_steps):
            prev = self._script_steps[self._script_index]
            self._emit_marker(f"{prev['phase']}_end", prev.get("label", ""), {"step_id": prev.get("id")})
        self._script_index += 1
        if self._script_index >= len(self._script_steps):
            self._stop_scripted_trial(auto=True)
            return
        step = self._script_steps[self._script_index]
        dur = float(step.get("duration_s", 10))
        self._script_step_end = time.monotonic() + dur
        self._emit_marker(f"{step['phase']}_start", step.get("label", ""), {"step_id": step.get("id"), "duration_s": dur})
        self.phase_banner.setText(f"[{self._script_index + 1}/{len(self._script_steps)}] {step.get('label', step['phase'])}")

    def _tick_script(self) -> None:
        now = time.monotonic()
        if self._mode == "auto_countdown":
            rem = self._auto_countdown_end - now
            if rem <= 0:
                self._start_scripted_trial()
            else:
                self.phase_banner.setText(
                    f"【自动倒计时】{rem:.1f} 秒后开始 5 分钟定点实验 · 请双臂斜前抬面向相机，确认 4 个 Tag 绿灯"
                )
            return
        if self._mode == "hand_eye":
            rem = self._hand_eye_end - now
            if rem <= 0:
                self._finish_hand_eye_capture()
            else:
                self.status_bar.setText(f"Stage 0 手眼采集中：请缓慢小幅转动面向相机的 IMU+Tag（剩余 {rem:.1f} 秒）")
            return
        if self._mode == "trial":
            if self.owner.session is None:
                self._stop_scripted_trial(auto=False)
                return
            if self._script_steps and self._script_index >= 0:
                elapsed = now - self._script_started
                if self._script_total_s > 0:
                    pct = int(min(1000, round(1000 * elapsed / self._script_total_s)))
                    self.trial_progress.setValue(pct)
                    if self._standalone_preview is not None:
                        self._standalone_preview.progress_bar.setVisible(True)
                        self._standalone_preview.progress_bar.setValue(pct)
                rem = self._script_step_end - now
                step = self._script_steps[self._script_index]
                # 5-second visual advance warning before the next checkpoint!
                next_idx = self._script_index + 1
                next_is_cp = (
                    next_idx < len(self._script_steps)
                    and self._script_steps[next_idx].get("phase") == "checkpoint"
                )
                if next_is_cp and 0.0 < rem <= 5.0:
                    self.phase_banner.setText(
                        f"即将进入定点校验 ({rem:.1f} s) · 请准备双臂斜前抬面向相机，让 4 个 Tag 清晰可见！"
                    )
                else:
                    self.phase_banner.setText(
                        f"[{self._script_index + 1}/{len(self._script_steps)}] {step.get('label', step['phase'])}  ·  剩余 {max(0.0, rem):.1f} s"
                    )
                if rem <= 0:
                    self._advance_script_step()

    def _emit_marker(self, phase: str, label: str, extra: dict | None = None) -> None:
        session = getattr(self.owner, "session", None)
        if session is None or not hasattr(session, "write_marker"):
            return
        try:
            entry = session.write_marker(phase, label, extra)
            self.eval_log.appendPlainText(f"  [t={entry['elapsed_s']:6.1f}s] {phase}: {label}")
        except Exception as exc:
            self.eval_log.appendPlainText(f"  打点失败：{exc}")

    def _toggle_manual_checkpoint(self) -> None:
        if not self._manual_cp_active:
            self._manual_cp_active = True
            self.btn_mark_cp.setText("手动打点：结束定点校验 (CP)")
            self._emit_marker("checkpoint_start", "手动定点校验开始")
        else:
            self._manual_cp_active = False
            self.btn_mark_cp.setText("手动打点：开始定点校验 (CP)")
            self._emit_marker("checkpoint_end", "手动定点校验结束")

    def _stop_scripted_trial(self, *, auto: bool = False) -> None:
        self._script_timer.stop()
        if self._mode != "trial":
            return
        if self._manual_cp_active:
            self._toggle_manual_checkpoint()
        elif not auto and 0 <= self._script_index < len(self._script_steps):
            cur = self._script_steps[self._script_index]
            self._emit_marker(f"{cur['phase']}_end", "提前结束阶段", {"step_id": cur.get("id")})
        was_auto = self._auto_stage is not None
        self._auto_stage = None
        self._mode = None
        session_path = self._active_session_path
        if self.owner.session is not None:
            self.owner._stop_session(auto=auto)
        self.start_trial_btn.setEnabled(True)
        self.stop_trial_btn.setEnabled(False)
        self.he_start_btn.setEnabled(True)
        self.full_auto_btn.setEnabled(True)
        self.cancel_auto_btn.setEnabled(False)
        for b in (self.btn_mark_cp, self.btn_mark_occ_s, self.btn_mark_occ_e, self.btn_mark_vert):
            b.setEnabled(False)
        if session_path is not None:
            self._last_trial_path = session_path
            self.eval_path_edit.setText(str(session_path))
            self.phase_banner.setText("录制已完成，可查看下方自动评估或点击“一键运行离线四路对比 + 出图”。")
            self.status_bar.setText(f"实验录制已保存至 {session_path}")
            if self._standalone_preview is not None:
                self._standalone_preview.progress_bar.setVisible(False)
            if auto and was_auto and self.auto_eval_check.isChecked():
                self._run_offline_eval()

    # ── Stage 3: One-Click Offline Eval & Plot ────────────────────────────────
    def _browse_eval_dir(self) -> None:
        root = self.current_data_root()
        start_dir = str(root if root.exists() else REPO_ROOT)
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "选择实验录制目录", start_dir)
        if chosen:
            self.eval_path_edit.setText(chosen)

    def _run_offline_eval(self) -> None:
        path_text = self.eval_path_edit.text().strip()
        if not path_text or not Path(path_text).is_dir():
            QtWidgets.QMessageBox.warning(self, "目录无效", "请先选择有效的实验录制目录。")
            return
        trial_dir = Path(path_text)
        out_dir = self.current_data_root() / "analysis" / f"{trial_dir.parent.name}_{trial_dir.name}_{datetime.now().strftime('%H%M%S')}"
        self.run_eval_btn.setEnabled(False)
        self.eval_log.appendPlainText(f"正在运行离线四路因果评估：{trial_dir} -> {out_dir}")

        def job():
            cmd = [
                sys.executable,
                str(EVAL_ROOT / "offline_eval.py"),
                str(trial_dir),
                "--output",
                str(out_dir),
                "--config",
                str(self.config_path),
                "--ablations",
            ]
            if self.extrinsics_path.is_file():
                cmd.extend(["--extrinsics", str(self.extrinsics_path)])
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            plot_cmd = [
                sys.executable,
                str(EVAL_ROOT / "plot_report.py"),
                str(out_dir / "eval_summary.json"),
                "--output",
                str(out_dir / "figures"),
            ]
            plot_res = subprocess.run(plot_cmd, capture_output=True, text=True, check=True)
            return {"stdout": res.stdout, "plot_stdout": plot_res.stdout, "output_dir": str(out_dir)}

        self._run_bg(job, self._on_eval_done)

    def _on_eval_done(self, result: dict) -> None:
        self.run_eval_btn.setEnabled(True)
        if result.get("stdout"):
            self.eval_log.appendPlainText(result["stdout"].strip())
        if result.get("plot_stdout"):
            self.eval_log.appendPlainText(result["plot_stdout"].strip())
        self.status_bar.setText(f"离线评估与图表生成完成：{result['output_dir']}")

    def _run_bg(self, fn, on_done) -> None:
        worker = _BackgroundWorker(fn, self)
        worker.finished_result.connect(on_done)
        worker.failed.connect(self._on_bg_failed)
        worker.finished.connect(worker.deleteLater)
        self._bg_worker = worker
        worker.start()

    def _on_bg_failed(self, msg: str) -> None:
        self.run_eval_btn.setEnabled(True)
        self.he_start_btn.setEnabled(True)
        self.start_trial_btn.setEnabled(True)
        self.eval_log.appendPlainText(f"执行失败：{msg}")
        self.he_log.appendPlainText(f"执行失败：{msg}")
        self.status_bar.setText(f"执行失败：{msg}")

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._refresh_imu_status()
        if not self._imu_timer.isActive():
            self._imu_timer.start()
        self._update_monitor_timer()

    def shutdown(self) -> None:
        self._disconnect_auto_calib()
        self._auto_stage = None
        self._monitor_timer.stop()
        self._imu_timer.stop()
        self._script_timer.stop()
        self._close_detector()
        if self._standalone_preview is not None:
            self._standalone_preview.close()
            self._standalone_preview = None
        if self._mode == "trial":
            self._stop_scripted_trial(auto=False)
        elif self._mode == "hand_eye":
            self._mode = None
            if self.owner.session is not None:
                self.owner._stop_session(auto=False)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._standalone_preview is not None and self._standalone_preview.isVisible():
            self._standalone_preview.close()
        self._monitor_timer.stop()
        self._imu_timer.stop()
        self._close_detector()
        super().closeEvent(event)
