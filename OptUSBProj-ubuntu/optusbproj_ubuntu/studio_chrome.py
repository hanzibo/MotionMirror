"""Presentation-only Studio chrome: top telemetry header, 3D viewport HUD, and PiP dock.

All buttons delegate directly to existing FusionWindow actions without owning any
acquisition, inference, recording, or robot control state.
"""

from __future__ import annotations

import time

from PySide6 import QtCore, QtGui, QtWidgets

from .camera_preview import CameraPreview
from .rgbd_pose import MODEL_SOURCES
from .skeleton import SENSOR_KEYS
from .studio_layout_prefs import LAYOUT_PRESETS
from .ui_theme import set_widget_role


def _make_pill(text: str, role: str = "pillIdle", tooltip: str = "") -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    if tooltip:
        label.setToolTip(tooltip)
    set_widget_role(label, role)
    return label


def _physical_busy(window) -> bool:
    physical = getattr(window, "real_robot_dialog", None)
    return physical is not None and (
        getattr(physical, "busy", False)
        or getattr(getattr(physical, "auto_start", None), "phase", "idle") != "idle"
    )


def _pause_real_robot(window) -> None:
    physical = getattr(window, "real_robot_dialog", None)
    if physical is None:
        return
    if hasattr(physical, "_pause"):
        physical._pause("顶部栏快速制动")
    elif hasattr(physical, "stop_button"):
        physical.stop_button.click()


class StudioHeaderBar(QtWidgets.QFrame):
    """Persistent top global telemetry and quick-action bar."""

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window_ref = window
        self.setObjectName("studioHeaderBar")
        set_widget_role(self, "studioHeader")
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)

        # Left brand cluster
        brand_mark = QtWidgets.QLabel("动")
        brand_mark.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        brand_mark.setFixedSize(26, 26)
        set_widget_role(brand_mark, "brandMark")
        layout.addWidget(brand_mark)

        brand_title = QtWidgets.QLabel("动映 Studio")
        set_widget_role(brand_title, "brandTitle")
        layout.addWidget(brand_title)

        self.mode_badge = _make_pill("IMU", "modeBadge", "当前姿态驱动模式")
        layout.addWidget(self.mode_badge)

        layout.addSpacing(4)

        # Center live telemetry pills
        self.imu_pill = _make_pill("IMU 0/15", "pillIdle", "已在线 WT901 节点数")
        self.camera_pill = _make_pill("相机 停止", "pillIdle", "RGB / RGB-D 采集状态")
        self.vision_pill = _make_pill("模型 未加载", "pillIdle", "视觉推理模型驻留与观测年龄")
        self.filter_pill = _make_pill("滤波 默认", "pillIdle", "当前视觉姿态滤波方案")
        for pill in (self.imu_pill, self.camera_pill, self.vision_pill, self.filter_pill):
            layout.addWidget(pill)

        layout.addStretch(1)

        # Layout preset selector
        self.layout_combo = QtWidgets.QComboBox()
        self.layout_combo.setAccessibleName("工作区布局预设")
        self.layout_combo.setToolTip("快速切换工作区比例与常用视图预设（不影响设备或推理状态）")
        for key, (label, _ratio, _tab, _pip) in LAYOUT_PRESETS.items():
            self.layout_combo.addItem(f"布局：{label}", key)
        set_widget_role(self.layout_combo, "headerCombo")
        layout.addWidget(self.layout_combo)

        # Right quick actions
        self.zero_button = QtWidgets.QPushButton("归零 Space")
        self.zero_button.setToolTip("立即对已连接 IMU 建立中立位基准（快捷键 Space）")
        self.zero_button.clicked.connect(window._zero_all)
        set_widget_role(self.zero_button, "headerAction")
        layout.addWidget(self.zero_button)

        self.record_button = QtWidgets.QPushButton("● 联合录制")
        self.record_button.setToolTip("开始或停止 IMU + 相机联合录制")
        self.record_button.setEnabled(not window.replay_mode)
        self.record_button.clicked.connect(window.toggle_session)
        set_widget_role(self.record_button, "headerAction")
        layout.addWidget(self.record_button)

        self.estop_button = QtWidgets.QPushButton("真机制动")
        self.estop_button.setToolTip("立即触发真机减速暂停（非物理急停）")
        set_widget_role(self.estop_button, "danger")
        self.estop_button.clicked.connect(lambda: _pause_real_robot(window))
        self.estop_button.hide()
        layout.addWidget(self.estop_button)

    def _set_pill(self, pill: QtWidgets.QLabel, text: str, role: str) -> None:
        if pill.text() != text:
            pill.setText(text)
        if pill.property("role") != role:
            set_widget_role(pill, role)

    def refresh(self) -> None:
        window = self.window_ref
        # Mode badge
        vision_name = MODEL_SOURCES.get(window.vision_metadata.get("backend"), "SAM")
        if window.replay_mode:
            mode_text = "回放模式"
        elif window.motion_source == "sam_hand_imu":
            mode_text = f"{vision_name} + 手背 IMU"
        elif window.motion_source == "sam":
            mode_text = f"纯视觉 · {vision_name}"
        else:
            mode_text = "IMU 链路"
        self._set_pill(self.mode_badge, mode_text, "modeBadge")

        # IMU online count
        try:
            seen = window.source.seen_devices(max_age=3.0)
        except Exception:
            seen = {}
        online = len(seen)
        total_slots = len(SENSOR_KEYS)
        if window.replay_mode:
            self._set_pill(self.imu_pill, f"IMU 回放", "pillInfo")
        elif online > 0:
            self._set_pill(self.imu_pill, f"IMU {online}/{total_slots}", "pillOk")
        else:
            self._set_pill(self.imu_pill, f"IMU 0/{total_slots}", "pillIdle")

        # Camera state
        if window.replay_mode:
            self._set_pill(self.camera_pill, "相机 回放", "pillInfo")
        elif window.camera_worker is not None:
            self._set_pill(self.camera_pill, "相机 运行", "pillInfo")
        else:
            self._set_pill(self.camera_pill, "相机 停止", "pillIdle")

        # Vision model & observation age
        if window.pose_worker is None and not window.replay_mode:
            self._set_pill(self.vision_pill, "模型 未加载", "pillIdle")
        elif not window.rgbd_pose_enabled.isChecked():
            self._set_pill(self.vision_pill, f"{vision_name} 暂停", "pillIdle")
        else:
            est = getattr(window, "last_pose_estimate", None)
            if est is None:
                self._set_pill(self.vision_pill, f"{vision_name} 等待帧", "pillWarn")
            else:
                age_ms = max(0.0, (time.monotonic_ns() - est.captured_mono_ns) / 1e6)
                if window.replay_mode:
                    self._set_pill(self.vision_pill, f"{vision_name} 回放", "pillInfo")
                elif age_ms <= 250.0:
                    self._set_pill(self.vision_pill, f"{vision_name} · {age_ms:.0f}ms", "pillOk")
                else:
                    self._set_pill(self.vision_pill, f"{vision_name} · {age_ms:.0f}ms", "pillWarn")

        # Visual filter mode
        vfilter = getattr(window, "visual_pose_filter", None)
        if vfilter is None:
            self._set_pill(self.filter_pill, "滤波 —", "pillIdle")
        else:
            mode = vfilter.selection[0]
            if mode == "visual_gate":
                self._set_pill(self.filter_pill, "视觉门控 v2", "pillInfo")
            elif mode == "one_euro":
                self._set_pill(self.filter_pill, "One Euro", "pillInfo")
            else:
                self._set_pill(self.filter_pill, "原始姿态", "pillIdle")

        # Recording quick toggle appearance
        if window.session is not None:
            if self.record_button.text() != "■ 停止录制":
                self.record_button.setText("■ 停止录制")
            if self.record_button.property("role") != "danger":
                set_widget_role(self.record_button, "danger")
        else:
            if self.record_button.text() != "● 联合录制":
                self.record_button.setText("● 联合录制")
            if self.record_button.property("role") != "headerAction":
                set_widget_role(self.record_button, "headerAction")

        # Safety-first hardware quick stop button
        self.estop_button.setVisible(_physical_busy(window))


class ViewportStage(QtWidgets.QFrame):
    """3D viewport wrapper providing camera preset HUD, PiP camera dock, and footer."""

    def __init__(self, window: QtWidgets.QMainWindow, view_widget: QtWidgets.QWidget) -> None:
        super().__init__(window)
        self.window_ref = window
        self.setObjectName("viewportStage")
        set_widget_role(self, "viewportStage")

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top HUD strip (docked above QOpenGLWidget to avoid Linux Wayland/X11 z-order flicker)
        hud = QtWidgets.QFrame(self)
        hud.setObjectName("viewportHud")
        set_widget_role(hud, "viewportHud")
        hud_layout = QtWidgets.QHBoxLayout(hud)
        hud_layout.setContentsMargins(8, 5, 8, 5)
        hud_layout.setSpacing(4)

        self.preset_buttons: dict[str, QtWidgets.QPushButton] = {}
        for key, label in (("front", "正视"), ("side", "侧视"), ("top", "顶视"), ("iso", "斜视")):
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(key == "front")
            set_widget_role(btn, "hudChip")
            btn.clicked.connect(lambda _checked=False, name=key: self._select_preset(name))
            hud_layout.addWidget(btn)
            self.preset_buttons[key] = btn

        reset_btn = QtWidgets.QPushButton("重置 R")
        reset_btn.setToolTip("重置 3D 视口相机（快捷键 R）")
        set_widget_role(reset_btn, "hudChip")
        reset_btn.clicked.connect(window.plotter.reset_camera)
        hud_layout.addWidget(reset_btn)
        self.reset_button = reset_btn

        hud_layout.addStretch(1)

        # Model display mode switcher: STL skeleton | MHR/SMPL mesh | Side-by-side
        self.display_mode_buttons: dict[str, QtWidgets.QPushButton] = {}
        for mode_key, label, tip in (
            ("stl", "STL 骨架", "显示 15 段固定骨长 STL 人体模型"),
            ("mesh", "MHR/SMPL", "在当前 3D 场景原地切换为 MHR 或 SMPL 人体网格"),
            ("side_by_side", "并排对比", "左侧 STL 骨架与右侧 MHR/SMPL 网格同台对照"),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(mode_key == getattr(window, "viewport_display_mode", "stl"))
            btn.setToolTip(tip)
            set_widget_role(btn, "hudChip")
            btn.clicked.connect(lambda _checked=False, m=mode_key: window.set_viewport_display_mode(m))
            hud_layout.addWidget(btn)
            self.display_mode_buttons[mode_key] = btn

        self.mesh_filter_button = QtWidgets.QPushButton("网格：原始预测")
        self.mesh_filter_button.setCheckable(True)
        set_widget_role(self.mesh_filter_button, "hudChip")
        self.mesh_filter_button.toggled.connect(self._sync_mesh_filter_from_hud)
        hud_layout.addWidget(self.mesh_filter_button)
        self.mesh_filter_button.setVisible(getattr(window, "viewport_display_mode", "stl") in ("mesh", "side_by_side"))
        if hasattr(window, "mesh_filter_status"):
            self.sync_mesh_filter_toggle(*window.mesh_filter_status())

        self.axes_button = QtWidgets.QPushButton("坐标轴 A")
        self.axes_button.setCheckable(True)
        self.axes_button.setChecked(window.axes_checkbox.isChecked())
        self.axes_button.setToolTip("显示/隐藏各部位局部坐标轴（快捷键 A）")
        set_widget_role(self.axes_button, "hudChip")
        self.axes_button.toggled.connect(self._sync_axes_from_hud)
        window.axes_checkbox.toggled.connect(self._sync_axes_from_checkbox)
        hud_layout.addWidget(self.axes_button)

        self.pip_button = QtWidgets.QPushButton("画中画")
        self.pip_button.setCheckable(True)
        self.pip_button.setChecked(False)
        self.pip_button.setToolTip("在 3D 视口下方展开/收起同步相机画中画（支持点击选人）")
        set_widget_role(self.pip_button, "hudChip")
        self.pip_button.toggled.connect(self.set_pip_visible)
        hud_layout.addWidget(self.pip_button)

        self.mesh_window_button = QtWidgets.QPushButton("独立网格 ↗")
        self.mesh_window_button.setToolTip("打开独立的 MHR / SMPL 3D 人体网格场景窗口（可拖至副屏）")
        set_widget_role(self.mesh_window_button, "hudChip")
        self.mesh_window_button.clicked.connect(window.open_standalone_mesh_window)
        hud_layout.addWidget(self.mesh_window_button)

        self.vrm_button = QtWidgets.QPushButton("VRM ↗")
        self.vrm_button.setToolTip("打开 VRM 虚拟角色实时动捕预览")
        set_widget_role(self.vrm_button, "hudChip")
        from .vrm_preview import open_preview
        self.vrm_button.clicked.connect(lambda: open_preview(window))
        hud_layout.addWidget(self.vrm_button)

        outer.addWidget(hud)

        # Primary 3D view widget (preserves original QtInteractor and any comparison headers)
        outer.addWidget(view_widget, 1)

        # Collapsible PiP camera mirror dock (zero duplicate capture pipeline)
        pip_dock = QtWidgets.QFrame(self)
        pip_dock.setObjectName("viewportPipDock")
        set_widget_role(pip_dock, "pipDock")
        pip_layout = QtWidgets.QVBoxLayout(pip_dock)
        pip_layout.setContentsMargins(8, 5, 8, 8)
        pip_layout.setSpacing(4)

        pip_head = QtWidgets.QHBoxLayout()
        pip_head.setContentsMargins(0, 0, 0, 0)
        pip_title = QtWidgets.QLabel("相机画中画 · 点击画面可选中目标人物")
        set_widget_role(pip_title, "hint")
        pip_head.addWidget(pip_title)
        pip_head.addStretch(1)

        detach_btn = QtWidgets.QPushButton("独立窗口 ↗")
        set_widget_role(detach_btn, "hudChip")
        detach_btn.clicked.connect(window._toggle_camera_preview_window)
        pip_head.addWidget(detach_btn)

        close_pip_btn = QtWidgets.QPushButton("收起")
        set_widget_role(close_pip_btn, "hudChip")
        close_pip_btn.clicked.connect(lambda: self.pip_button.setChecked(False))
        pip_head.addWidget(close_pip_btn)
        pip_layout.addLayout(pip_head)

        self.pip_preview = CameraPreview(pip_dock)
        self.pip_preview.setMinimumHeight(132)
        self.pip_preview.setMaximumHeight(200)
        self.pip_preview.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.pip_preview.image_clicked.connect(window._click_person)
        pip_layout.addWidget(self.pip_preview)

        pip_dock.hide()
        outer.addWidget(pip_dock)
        self.pip_dock = pip_dock

        # Bottom compact monospace telemetry footer
        footer = QtWidgets.QFrame(self)
        footer.setObjectName("viewportFooter")
        set_widget_role(footer, "viewportFooter")
        footer_layout = QtWidgets.QHBoxLayout(footer)
        footer_layout.setContentsMargins(10, 4, 10, 4)
        footer_layout.setSpacing(10)

        self.footer_left = QtWidgets.QLabel("就绪")
        set_widget_role(self.footer_left, "viewportMetric")
        footer_layout.addWidget(self.footer_left, 1)

        self.footer_right = QtWidgets.QLabel("Space 归零 · R 重置视角 · A 坐标轴")
        set_widget_role(self.footer_right, "hint")
        footer_layout.addWidget(self.footer_right)

        outer.addWidget(footer)
        self.hud = hud
        self.footer = footer

    def _select_preset(self, preset: str) -> None:
        for name, button in self.preset_buttons.items():
            with QtCore.QSignalBlocker(button):
                button.setChecked(name == preset)
        self.window_ref._set_camera_preset(preset)

    def _sync_axes_from_hud(self, checked: bool) -> None:
        if self.window_ref.axes_checkbox.isChecked() != checked:
            self.window_ref.axes_checkbox.setChecked(checked)

    def _sync_axes_from_checkbox(self, checked: bool) -> None:
        if self.axes_button.isChecked() != checked:
            with QtCore.QSignalBlocker(self.axes_button):
                self.axes_button.setChecked(checked)

    def set_pip_visible(self, visible: bool) -> None:
        self.pip_dock.setVisible(visible)
        if visible:
            source_pixmap = getattr(self.window_ref.camera_preview, "_original", None)
            if source_pixmap is not None and not source_pixmap.isNull():
                self.pip_preview._original = QtGui.QPixmap(source_pixmap)
                self.pip_preview._rescale()

    def _sync_mesh_filter_from_hud(self, checked: bool) -> None:
        if hasattr(self.window_ref, "set_mesh_filter_display"):
            self.window_ref.set_mesh_filter_display(checked)

    def sync_mesh_filter_toggle(self, available: bool, active: bool, mode: str) -> None:
        from .studio_mesh_stage import format_mesh_filter_toggle

        text, tip = format_mesh_filter_toggle(available, active, mode)
        with QtCore.QSignalBlocker(self.mesh_filter_button):
            self.mesh_filter_button.setEnabled(bool(available))
            self.mesh_filter_button.setChecked(bool(available and active))
            self.mesh_filter_button.setText(text)
            self.mesh_filter_button.setToolTip(tip)

    def sync_display_mode(self, mode: str) -> None:
        for key, button in self.display_mode_buttons.items():
            with QtCore.QSignalBlocker(button):
                button.setChecked(key == mode)
        self.mesh_filter_button.setVisible(mode in ("mesh", "side_by_side"))
        if hasattr(self.window_ref, "mesh_filter_status"):
            self.sync_mesh_filter_toggle(*self.window_ref.mesh_filter_status())

    def refresh_footer(self) -> None:
        window = self.window_ref
        mode = getattr(window, "viewport_display_mode", "stl")
        parts = [f"来源 {window.motion_source.upper()}"]
        if mode in ("mesh", "side_by_side"):
            frame = getattr(window, "last_mesh_frame", None)
            if frame is not None:
                from .studio_mesh_stage import MESH_FILTER_STATE_LABELS, MODEL_KIND_LABELS
                src = MODEL_SOURCES.get(frame.source, frame.source.upper())
                kind = MODEL_KIND_LABELS.get(frame.model_kind, frame.model_kind.upper())
                state = MESH_FILTER_STATE_LABELS.get(frame.filter_mode, "原始预测")
                parts.append(f"{src} {kind} · {state} · {len(frame.vertices):,} 顶点")
            else:
                parts.append("等待 MHR/SMPL 网格帧（请启动 SAM / InstantHMR / FAB）")
        timing = getattr(window, "_pose_timing_text", "")
        if timing:
            parts.append(timing)
        elif window.camera_worker is not None:
            parts.append(f"相机帧 {getattr(window, 'camera_count', 0)}")
        if window.session is not None:
            parts.append("● 联合录制中")
        self.footer_left.setText("  ·  ".join(parts))
