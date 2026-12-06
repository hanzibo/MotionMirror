"""Visual dual-view calibration pose coach with live static-hold countdown gauge.

Designed for 1.5–2.5 m distance glanceability while wearing WT901 IMUs in front
of the RGB-D camera:
  - Front mirrored posture illustration (scope-aware: bilateral / left / right / torso)
  - Top-down orientation compass distinguishing forward (0 deg), oblique (30-45 deg),
    and lateral (90 deg) arm raises at a glance
  - Large circular countdown ring with explicit static-hold sampling annotation
    (distinguishing prepare/adjust vs. hold-still sampling & settling buffer)
  - Step progress strip and "Next up" anticipatory cue
  - Full dark/light studio theme auto-synchronization
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import weakref

from PySide6 import QtCore, QtGui, QtWidgets

from .ui_theme import current_theme_scheme, register_theme_listener


@dataclass(frozen=True)
class PoseGuideState:
    phase: str = "idle"  # idle | delay | prepare | hold | validation | tail | complete | cancelled
    step_key: str = "neutral"
    step_title: str = "等待开始标定"
    scope: str = "bilateral"  # bilateral | right | left | torso
    step_index: int = 0
    total_steps: int = 0
    remaining_s: float = 0.0
    duration_s: float = 0.0
    next_title: str = ""
    cue_text: str = "站直、面向相机，确认参与部位设备在线后点击开始。"
    sample_note: str = ""


_POSE_MAP: dict[str, str] = {
    "still": "still",
    "neutral": "neutral",
    "neutral_return": "neutral",
    "return": "neutral",
    "down": "neutral",
    "forward": "forward",
    "forward_repeat": "forward",
    "check_forward": "forward",
    "forward_check": "forward",
    "oblique": "oblique",
    "oblique_repeat": "oblique",
    "lateral": "lateral",
    "lateral_repeat": "lateral",
    "validation": "validation",
    "tail": "tail",
}

_POSE_KEYPOINTS_TEXT: dict[str, str] = {
    "still": "保持安静平稳，允许自然支撑，等待零偏稳定",
    "neutral": "站直面向相机 · 手臂自然下垂 · 肘腕伸直",
    "forward": "肘腕伸直 · 正前方平举至水平（0°）· 躯干不晃",
    "oblique": "向身体外侧展开 30–45°、抬高 45–70° · 避开正面遮挡",
    "lateral": "肘腕伸直 · 水平侧平举（90° T 字）· 不耸肩不侧倾",
    "validation": "自由交替前举、侧举、屈肘与轻转 · 每姿态停 2–3 秒",
    "tail": "动作已完成 · 原地保持静止等待自动结束",
}

_TORSO_KEYPOINTS_TEXT: dict[str, str] = {
    "neutral": "自然直立 · 骨盆稳定不动",
    "forward": "上身向前倾约 30–45° · 骨盆保持不动",
    "lateral": "上身向右侧屈约 20–30° · 骨盆保持不动",
}


def canonical_pose(step_key: str) -> str:
    return _POSE_MAP.get(step_key, "neutral")


def scope_from_part(part: str) -> str:
    if part == "torso":
        return "torso"
    if part.startswith("left_"):
        return "left"
    if part.startswith("right_"):
        return "right"
    return "bilateral"


def _palette_colors(scheme: str, phase: str) -> dict[str, QtGui.QColor]:
    dark = scheme != "light"
    if dark:
        base = {
            "card_bg": "#151A23",
            "panel_bg": "#11151D",
            "panel_border": "#263042",
            "text": "#F1F5F9",
            "subtext": "#94A3B8",
            "body_fill": "#334155",
            "body_stroke": "#64748B",
            "inactive_limb": "#475569",
            "guide_line": "#334155",
            "ring_track": "#222B3B",
            "dot_done": "#22C55E",
            "dot_idle": "#334155",
        }
    else:
        base = {
            "card_bg": "#FFFFFF",
            "panel_bg": "#F8FAFC",
            "panel_border": "#CBD5E1",
            "text": "#0F172A",
            "subtext": "#475569",
            "body_fill": "#CBD5E1",
            "body_stroke": "#64748B",
            "inactive_limb": "#94A3B8",
            "guide_line": "#CBD5E1",
            "ring_track": "#E2E8F0",
            "dot_done": "#16A34A",
            "dot_idle": "#CBD5E1",
        }

    phase_accents = {
        "idle": ("#38BDF8" if dark else "#0284C7", "#152538" if dark else "#E0F2FE"),
        "delay": ("#F59E0B" if dark else "#D97706", "#2E2212" if dark else "#FEF3C7"),
        "prepare": ("#F59E0B" if dark else "#D97706", "#2E2212" if dark else "#FEF3C7"),
        "hold": ("#22C55E" if dark else "#16A34A", "#102A1E" if dark else "#DCFCE7"),
        "validation": ("#38BDF8" if dark else "#0284C7", "#132538" if dark else "#E0F2FE"),
        "tail": ("#60A5FA" if dark else "#2563EB", "#172338" if dark else "#DBEAFE"),
        "complete": ("#22C55E" if dark else "#16A34A", "#102A1E" if dark else "#DCFCE7"),
        "cancelled": ("#EF4444" if dark else "#DC2626", "#33171A" if dark else "#FEE2E2"),
    }
    accent, accent_bg = phase_accents.get(phase, phase_accents["idle"])
    base["accent"] = accent
    base["accent_bg"] = accent_bg
    base["card_border"] = accent if phase in ("prepare", "hold", "delay", "cancelled") else base["panel_border"]
    return {k: QtGui.QColor(v) for k, v in base.items()}


class CalibrationPoseGuideWindow(QtWidgets.QDialog):
    """Detachable large-screen / second-monitor window for calibration pose coaching."""

    dock_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("标定动作引导（独立大窗 · 支持副屏与全屏）")
        self.resize(1180, 560)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        hint = QtWidgets.QLabel("可拖拽至副屏显示器并最大化或全屏显示，方便远处清晰观看标定姿势与静止倒计时。")
        bar.addWidget(hint, 1)

        self.ontop_check = QtWidgets.QCheckBox("窗口置顶")
        self.ontop_check.toggled.connect(self._toggle_on_top)
        bar.addWidget(self.ontop_check)

        self.fullscreen_btn = QtWidgets.QPushButton("全屏显示 (F11)")
        self.fullscreen_btn.clicked.connect(self._toggle_fullscreen)
        bar.addWidget(self.fullscreen_btn)

        self.dock_btn = QtWidgets.QPushButton("关闭独立大窗")
        self.dock_btn.clicked.connect(self._request_dock)
        bar.addWidget(self.dock_btn)
        layout.addLayout(bar)

        self.guide = CalibrationPoseGuideWidget(self, standalone=True)
        layout.addWidget(self.guide, 1)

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

    def _request_dock(self) -> None:
        self._exit_fullscreen()
        self.hide()
        self.dock_requested.emit()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        event.accept()
        self.dock_requested.emit()


class CalibrationPoseGuideWidget(QtWidgets.QWidget):
    """Dual-view visual posture coach + static-hold countdown gauge."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, standalone: bool = False) -> None:
        super().__init__(parent)
        self._state = PoseGuideState()
        self._standalone = bool(standalone)
        self._detached_window: CalibrationPoseGuideWindow | None = None
        if self._standalone:
            self.setMinimumSize(640, 300)
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Expanding,
            )
            self.popout_button = None
        else:
            self.setMinimumHeight(236)
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            self.popout_button = QtWidgets.QPushButton("独立大窗", self)
            self.popout_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            self.popout_button.setToolTip("弹出可拖拽至副屏/全屏显示的放大标定提示窗口")
            self.popout_button.setFixedHeight(22)
            self.popout_button.clicked.connect(self.toggle_standalone_window)
            self._position_popout_button()
        ref = weakref.ref(self)

        def _on_theme(_scheme: str, widget_ref=ref):
            w = widget_ref()
            if w is None:
                return False
            w.update()
            return True

        register_theme_listener(_on_theme)

    @property
    def standalone_window(self) -> CalibrationPoseGuideWindow | None:
        return self._detached_window

    def _position_popout_button(self) -> None:
        if self.popout_button is None:
            return
        btn_w = max(72, self.popout_button.sizeHint().width() + 8)
        self.popout_button.setFixedWidth(btn_w)
        self.popout_button.move(max(12, self.width() - btn_w - 14), 12)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_popout_button()

    def toggle_standalone_window(self) -> None:
        if self._standalone:
            return
        if self._detached_window is not None and self._detached_window.isVisible():
            self._detached_window.hide()
            self._on_detached_closed()
            return
        if self._detached_window is None:
            self._detached_window = CalibrationPoseGuideWindow(self.window())
            self._detached_window.dock_requested.connect(self._on_detached_closed)
            self.destroyed.connect(self._close_detached_on_destroy)
        self._mirror_state_to_detached()
        if self.popout_button is not None:
            self.popout_button.setText("独立窗已开")
            self._position_popout_button()
        self._detached_window.show()
        self._detached_window.raise_()
        self._detached_window.activateWindow()

    def _on_detached_closed(self) -> None:
        if self.popout_button is not None:
            self.popout_button.setText("独立大窗")
            self._position_popout_button()

    def _close_detached_on_destroy(self) -> None:
        win = self._detached_window
        self._detached_window = None
        if win is not None:
            try:
                win.close()
            except RuntimeError:
                pass

    def _mirror_state_to_detached(self) -> None:
        if self._detached_window is None:
            return
        s = self._state
        self._detached_window.guide.set_state(
            phase=s.phase,
            step_key=s.step_key,
            step_title=s.step_title,
            scope=s.scope,
            step_index=s.step_index,
            total_steps=s.total_steps,
            remaining_s=s.remaining_s,
            duration_s=s.duration_s,
            next_title=s.next_title,
            cue_text=s.cue_text,
            sample_note=s.sample_note,
        )

    def _ui_scale(self) -> float:
        if not self._standalone:
            return 1.0
        return max(1.0, min(self.width() / 680.0, self.height() / 250.0))

    @property
    def state(self) -> PoseGuideState:
        return self._state

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(680, 248)

    def set_state(
        self,
        *,
        phase: str = "idle",
        step_key: str = "neutral",
        step_title: str = "等待开始标定",
        scope: str = "bilateral",
        step_index: int = 0,
        total_steps: int = 0,
        remaining_s: float = 0.0,
        duration_s: float = 0.0,
        next_title: str = "",
        cue_text: str = "",
        sample_note: str = "",
    ) -> None:
        pose = canonical_pose(step_key)
        if not cue_text:
            if scope == "torso":
                cue_text = _TORSO_KEYPOINTS_TEXT.get(pose, "保持骨盆稳定，按提示完成躯干姿态")
            else:
                cue_text = _POSE_KEYPOINTS_TEXT.get(pose, "")
        self._state = PoseGuideState(
            phase=phase,
            step_key=step_key,
            step_title=step_title,
            scope=scope,
            step_index=step_index,
            total_steps=total_steps,
            remaining_s=max(0.0, float(remaining_s)),
            duration_s=max(0.0, float(duration_s)),
            next_title=next_title,
            cue_text=cue_text,
            sample_note=sample_note,
        )
        self.update()
        self._mirror_state_to_detached()

    def _phase_badge_text(self) -> tuple[str, str]:
        s = self._state
        if s.phase == "delay":
            return "准备入镜", "尚未开始录制"
        if s.phase == "prepare":
            return "摆好姿势", "调整阶段 · 尚未采样"
        if s.phase == "hold":
            elapsed = max(0.0, s.duration_s - s.remaining_s) if s.duration_s > 0 else 0.0
            if s.duration_s >= 2.0 and elapsed < 0.5:
                return "保持静止 · 稳态缓冲", "请保持静止（0.5s 缓冲中）"
            return "保持静止 · 正在采样", "请勿移动身体或手臂"
        if s.phase == "validation":
            return "自由活动验证", "轮换动作，每姿态停 2–3 秒"
        if s.phase == "tail":
            return "结束保护 · 保持静止", "末尾 3 秒将自动剔除"
        if s.phase == "complete":
            return "录制完成", "动作采集已结束"
        if s.phase == "cancelled":
            return "已取消", "本轮标定已中止"
        return "动作示意图", "开始后将按步骤实时倒计时引导"

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)

        s = self._state
        scheme = current_theme_scheme()
        colors = _palette_colors(scheme, s.phase)
        rect = QtCore.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)

        # Outer card background & phase-colored border
        ui_scale = self._ui_scale()
        pad = 12.0 * ui_scale
        card_pen = QtGui.QPen(colors["card_border"], (2.0 if s.phase in ("hold", "prepare", "delay") else 1.2) * ui_scale)
        painter.setPen(card_pen)
        painter.setBrush(colors["card_bg"])
        painter.drawRoundedRect(rect, 10.0 * min(ui_scale, 1.8), 10.0 * min(ui_scale, 1.8))

        # Top header bar (phase pill + step title + next step preview)
        header_h = 30.0 * ui_scale
        popout_reserve = (self.popout_button.width() + 10.0) if self.popout_button is not None else 0.0
        header_rect = QtCore.QRectF(
            rect.left() + pad,
            rect.top() + 8.0 * ui_scale,
            max(120.0, rect.width() - 2 * pad - popout_reserve),
            header_h,
        )
        self._draw_header(painter, header_rect, colors)

        # Bottom step timeline & keypoint cue strip
        footer_h = 30.0 * ui_scale
        footer_rect = QtCore.QRectF(
            rect.left() + pad,
            rect.bottom() - footer_h - 6.0 * ui_scale,
            rect.width() - 2 * pad,
            footer_h,
        )
        self._draw_footer(painter, footer_rect, colors)

        # Center 3-zone visual coaching area
        body_top = header_rect.bottom() + 8.0 * ui_scale
        body_h = max(110.0, footer_rect.top() - body_top - 8.0 * ui_scale)
        body_w = rect.width() - 2 * pad
        gap = 10.0 * ui_scale
        front_w = body_w * 0.37
        top_w = body_w * 0.30
        gauge_w = body_w - front_w - top_w - 2 * gap

        front_rect = QtCore.QRectF(rect.left() + pad, body_top, front_w, body_h)
        top_rect = QtCore.QRectF(front_rect.right() + gap, body_top, top_w, body_h)
        gauge_rect = QtCore.QRectF(top_rect.right() + gap, body_top, gauge_w, body_h)

        for sub in (front_rect, top_rect, gauge_rect):
            painter.setPen(QtGui.QPen(colors["panel_border"], max(1.0, ui_scale * 0.8)))
            painter.setBrush(colors["panel_bg"])
            painter.drawRoundedRect(sub, 8.0 * min(ui_scale, 1.8), 8.0 * min(ui_scale, 1.8))

        self._draw_front_figure(painter, front_rect, colors)
        self._draw_topdown_compass(painter, top_rect, colors)
        self._draw_countdown_gauge(painter, gauge_rect, colors)
        painter.end()

    def _draw_header(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        colors: dict[str, QtGui.QColor],
    ) -> None:
        s = self._state
        ui_scale = self._ui_scale()
        badge_text, _ = self._phase_badge_text()

        # Phase pill
        badge_font = QtGui.QFont(self.font())
        badge_font.setPointSize(int(round(9 * ui_scale)))
        badge_font.setBold(True)
        painter.setFont(badge_font)
        fm = QtGui.QFontMetricsF(badge_font)
        pill_w = fm.horizontalAdvance(badge_text) + 18 * ui_scale
        pill_h = 24.0 * ui_scale
        pill_rect = QtCore.QRectF(rect.left(), rect.center().y() - pill_h * 0.5, pill_w, pill_h)
        painter.setPen(QtGui.QPen(colors["accent"], 1.2 * ui_scale))
        painter.setBrush(colors["accent_bg"])
        painter.drawRoundedRect(pill_rect, pill_h * 0.5, pill_h * 0.5)
        painter.setPen(colors["accent"])
        painter.drawText(pill_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge_text)

        # Next-up anticipatory pill on the right
        right_edge = rect.right()
        if s.next_title and s.phase in ("delay", "prepare", "hold", "validation"):
            next_text = f"下一步 → {s.next_title}"
            next_font = QtGui.QFont(self.font())
            next_font.setPointSize(int(round(9 * ui_scale)))
            painter.setFont(next_font)
            nfm = QtGui.QFontMetricsF(next_font)
            nw = min(rect.width() * 0.34, nfm.horizontalAdvance(next_text) + 16 * ui_scale)
            nh = 22.0 * ui_scale
            next_rect = QtCore.QRectF(rect.right() - nw, rect.center().y() - nh * 0.5, nw, nh)
            painter.setPen(QtGui.QPen(colors["panel_border"], 1.0 * ui_scale))
            painter.setBrush(colors["panel_bg"])
            painter.drawRoundedRect(next_rect, 6.0 * ui_scale, 6.0 * ui_scale)
            painter.setPen(colors["subtext"])
            elided_next = nfm.elidedText(next_text, QtCore.Qt.TextElideMode.ElideRight, nw - 12 * ui_scale)
            painter.drawText(next_rect, QtCore.Qt.AlignmentFlag.AlignCenter, elided_next)
            right_edge = next_rect.left() - 8 * ui_scale

        # Step title in the middle
        title_font = QtGui.QFont(self.font())
        title_font.setPointSize(int(round(11 * ui_scale)))
        title_font.setBold(True)
        painter.setFont(title_font)
        tfm = QtGui.QFontMetricsF(title_font)
        prefix = f"{s.step_index + 1}/{s.total_steps} · " if s.total_steps > 0 and s.phase not in ("idle", "complete", "cancelled") else ""
        title_text = prefix + s.step_title
        title_rect = QtCore.QRectF(pill_rect.right() + 10 * ui_scale, rect.top(), max(40.0, right_edge - pill_rect.right() - 10 * ui_scale), rect.height())
        painter.setPen(colors["text"])
        elided_title = tfm.elidedText(title_text, QtCore.Qt.TextElideMode.ElideRight, title_rect.width())
        painter.drawText(
            title_rect,
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            elided_title,
        )

    def _draw_front_figure(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        colors: dict[str, QtGui.QColor],
    ) -> None:
        s = self._state
        pose = canonical_pose(s.step_key)

        # Panel caption
        ui_scale = self._ui_scale()
        cap_font = QtGui.QFont(self.font())
        cap_font.setPointSize(int(round(8 * ui_scale)))
        painter.setFont(cap_font)
        painter.setPen(colors["subtext"])
        cap_h = 16.0 * ui_scale
        painter.drawText(
            QtCore.QRectF(rect.left() + 8 * ui_scale, rect.top() + 4 * ui_scale, rect.width() - 16 * ui_scale, cap_h),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            "正面示意（面向屏幕镜像）",
        )

        # Coordinate origin for stylized human figure
        cx = rect.center().x()
        top_y = rect.top() + 26 * ui_scale
        avail_h = max(80.0, rect.height() - 34 * ui_scale)
        scale = min(rect.width() / 165.0, avail_h / 128.0)

        def pt(dx: float, dy: float) -> QtCore.QPointF:
            return QtCore.QPointF(cx + dx * scale, top_y + dy * scale)

        # Subtle vertical center alignment line
        guide_pen = QtGui.QPen(colors["guide_line"], max(1.0, ui_scale * 0.8), QtCore.Qt.PenStyle.DashLine)
        painter.setPen(guide_pen)
        painter.drawLine(pt(0, 4), pt(0, 118))

        # Mirror labels: when facing the screen, user's RIGHT arm appears on the screen's RIGHT side
        painter.setPen(colors["subtext"])
        lbl_w = 52.0 * ui_scale
        lbl_h = 16.0 * ui_scale
        painter.drawText(
            QtCore.QRectF(rect.left() + 8 * ui_scale, rect.bottom() - lbl_h - 4 * ui_scale, lbl_w, lbl_h),
            QtCore.Qt.AlignmentFlag.AlignLeft,
            "左 L",
        )
        painter.drawText(
            QtCore.QRectF(rect.right() - lbl_w - 8 * ui_scale, rect.bottom() - lbl_h - 4 * ui_scale, lbl_w, lbl_h),
            QtCore.Qt.AlignmentFlag.AlignRight,
            "右 R",
        )

        # Torso lean offsets for torso calibration
        torso_dx = 0.0
        torso_dy = 0.0
        if s.scope == "torso":
            if pose == "lateral":
                torso_dx = 16.0  # lean to user's right
                torso_dy = 4.0
            elif pose == "forward":
                torso_dy = 12.0  # forward bow foreshortening

        # Legs (neutral grounded stance)
        leg_pen = QtGui.QPen(colors["inactive_limb"], max(3.5, 5.5 * scale), QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(leg_pen)
        painter.drawLine(pt(-10, 74), pt(-12, 116))
        painter.drawLine(pt(10, 74), pt(12, 116))

        # Pelvis
        painter.setPen(QtGui.QPen(colors["body_stroke"], 1.2))
        painter.setBrush(colors["body_fill"])
        pelvis = QtCore.QRectF(pt(-15, 65), pt(15, 77))
        painter.drawRoundedRect(pelvis, 4 * scale, 4 * scale)

        # Torso polygon
        torso_poly = QtGui.QPolygonF([
            pt(-17 + torso_dx, 28 + torso_dy),
            pt(17 + torso_dx, 28 + torso_dy),
            pt(13, 66),
            pt(-13, 66),
        ])
        torso_active = s.scope == "torso"
        painter.setPen(QtGui.QPen(colors["accent"] if torso_active else colors["body_stroke"], 2.0 if torso_active else 1.2))
        painter.setBrush(colors["accent_bg"] if torso_active else colors["body_fill"])
        painter.drawPolygon(torso_poly)

        # Head
        head_center = pt(torso_dx * 1.15, 14 + torso_dy)
        head_r = 10.5 * scale
        painter.setPen(QtGui.QPen(colors["body_stroke"], 1.4))
        painter.setBrush(colors["body_fill"])
        painter.drawEllipse(head_center, head_r, head_r)

        # Compute arm targets for left (sign=-1) and right (sign=+1)
        active_left = s.scope in ("bilateral", "left")
        active_right = s.scope in ("bilateral", "right")

        def draw_arm(sign: float, active: bool) -> None:
            shoulder = pt(sign * 19 + torso_dx, 32 + torso_dy)
            effective_pose = pose if active else "neutral"
            if effective_pose in ("neutral", "still", "tail"):
                elbow = pt(sign * 22 + torso_dx, 56 + torso_dy)
                hand = pt(sign * 23 + torso_dx, 80 + torso_dy)
            elif effective_pose == "forward":
                # Foreshortened straight toward viewer + depth ring at hand
                elbow = pt(sign * 21, 35)
                hand = pt(sign * 22, 38)
            elif effective_pose == "oblique":
                # 30–45 deg outward & 45–70 deg upward
                elbow = pt(sign * 42, 23)
                hand = pt(sign * 60, 13)
            elif effective_pose == "lateral":
                # Horizontal T-pose
                elbow = pt(sign * 46, 32)
                hand = pt(sign * 71, 32)
            elif effective_pose == "validation":
                # Dynamic expressive raise
                elbow = pt(sign * 44, 26)
                hand = pt(sign * 56, 10)
            else:
                elbow = pt(sign * 22, 56)
                hand = pt(sign * 23, 80)

            limb_color = colors["accent"] if active else colors["inactive_limb"]
            width = max(4.0, (6.2 if active else 4.6) * scale)
            painter.setPen(QtGui.QPen(limb_color, width, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
            painter.drawLine(shoulder, elbow)
            painter.drawLine(elbow, hand)

            # Special visual depth indicator for straight-forward raise
            if active and effective_pose == "forward":
                ring_pen = QtGui.QPen(colors["accent"], 1.8)
                painter.setPen(ring_pen)
                painter.setBrush(colors["accent_bg"])
                painter.drawEllipse(hand, 8.5 * scale, 8.5 * scale)
                painter.setBrush(colors["accent"])
                painter.drawEllipse(hand, 3.2 * scale, 3.2 * scale)
            else:
                # Joint dots (shoulder, elbow, hand)
                painter.setPen(QtGui.QPen(colors["panel_bg"], 1.2))
                painter.setBrush(limb_color)
                for p, rad in ((shoulder, 3.2), (elbow, 2.8), (hand, 3.6 if active else 2.6)):
                    painter.drawEllipse(p, rad * scale, rad * scale)

            # Subtle motion arrow cue for prepare/delay phase
            if active and s.phase in ("prepare", "delay") and effective_pose in ("oblique", "lateral"):
                arc_pen = QtGui.QPen(colors["accent"], 1.4, QtCore.Qt.PenStyle.DashLine)
                painter.setPen(arc_pen)
                painter.drawLine(pt(sign * 24, 68), hand)

        draw_arm(-1.0, active_left)
        draw_arm(1.0, active_right)

        # Forward/lateral arrow for torso calibration
        if torso_active and pose in ("forward", "lateral"):
            arrow_pen = QtGui.QPen(colors["accent"], 2.0, QtCore.Qt.PenStyle.DashLine)
            painter.setPen(arrow_pen)
            if pose == "lateral":
                painter.drawLine(pt(0, 14), pt(26, 18))
            else:
                painter.drawEllipse(pt(0, 26), 10 * scale, 10 * scale)

    def _draw_topdown_compass(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        colors: dict[str, QtGui.QColor],
    ) -> None:
        s = self._state
        pose = canonical_pose(s.step_key)

        ui_scale = self._ui_scale()
        cap_font = QtGui.QFont(self.font())
        cap_font.setPointSize(int(round(8 * ui_scale)))
        painter.setFont(cap_font)
        painter.setPen(colors["subtext"])
        painter.drawText(
            QtCore.QRectF(rect.left() + 8 * ui_scale, rect.top() + 4 * ui_scale, rect.width() - 16 * ui_scale, 16 * ui_scale),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            "俯视角度（▲ 面向相机）",
        )

        cx = rect.center().x()
        cy = rect.top() + rect.height() * 0.62
        radius = min(rect.width() * 0.36, rect.height() * 0.36)

        # Reference semicircle & radial guides (0 deg front, 40 deg oblique, 90 deg lateral)
        guide_pen = QtGui.QPen(colors["guide_line"], 1.0, QtCore.Qt.PenStyle.DashLine)
        painter.setPen(guide_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        arc_box = QtCore.QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
        painter.drawArc(arc_box, 0 * 16, 180 * 16)
        # Forward 0 deg line
        painter.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(cx, cy - radius - 4))
        # Lateral 90 deg line
        painter.drawLine(QtCore.QPointF(cx - radius - 4, cy), QtCore.QPointF(cx + radius + 4, cy))

        # Camera triangle marker at top
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(colors["subtext"])
        cam_tri = QtGui.QPolygonF([
            QtCore.QPointF(cx, cy - radius - 11),
            QtCore.QPointF(cx - 4.5, cy - radius - 4),
            QtCore.QPointF(cx + 4.5, cy - radius - 4),
        ])
        painter.drawPolygon(cam_tri)

        # Draw shaded target rays/sectors for active arms
        active_sides = []
        if s.scope in ("bilateral", "left"):
            active_sides.append(-1.0)
        if s.scope in ("bilateral", "right"):
            active_sides.append(1.0)

        angle_caption = "0° 下垂"
        for sign in active_sides:
            sh_x = cx + sign * (radius * 0.24)
            sh_y = cy
            if pose == "forward":
                angle_caption = "0° 正前平举"
                end = QtCore.QPointF(sh_x, cy - radius * 0.92)
                painter.setPen(QtGui.QPen(colors["accent"], 3.2, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(sh_x, sh_y), end)
                painter.setBrush(colors["accent"])
                painter.drawEllipse(end, 3.6, 3.6)
            elif pose == "oblique":
                angle_caption = "30°–45° 斜前展开"
                # Shaded 30-45 degree wedge
                wedge = QtGui.QPainterPath()
                wedge.moveTo(sh_x, sh_y)
                for deg in (30, 38, 45):
                    rad = math.radians(deg)
                    wedge.lineTo(sh_x + sign * math.sin(rad) * radius * 0.92, sh_y - math.cos(rad) * radius * 0.92)
                wedge.closeSubpath()
                fill = QtGui.QColor(colors["accent"])
                fill.setAlpha(60)
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(fill)
                painter.drawPath(wedge)

                rad = math.radians(38)
                end = QtCore.QPointF(sh_x + sign * math.sin(rad) * radius * 0.92, sh_y - math.cos(rad) * radius * 0.92)
                painter.setPen(QtGui.QPen(colors["accent"], 3.2, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(sh_x, sh_y), end)
                painter.setBrush(colors["accent"])
                painter.drawEllipse(end, 3.6, 3.6)
            elif pose == "lateral":
                angle_caption = "90° 水平侧平举"
                end = QtCore.QPointF(cx + sign * radius * 0.96, cy)
                painter.setPen(QtGui.QPen(colors["accent"], 3.2, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(sh_x, sh_y), end)
                painter.setBrush(colors["accent"])
                painter.drawEllipse(end, 3.6, 3.6)
            elif pose == "validation":
                angle_caption = "多方向自由验证"
                for deg in (0, 40, 85):
                    rad = math.radians(deg)
                    end = QtCore.QPointF(sh_x + sign * math.sin(rad) * radius * 0.85, sh_y - math.cos(rad) * radius * 0.85)
                    painter.setPen(QtGui.QPen(colors["accent"], 1.8, QtCore.Qt.PenStyle.DashLine))
                    painter.drawLine(QtCore.QPointF(sh_x, sh_y), end)
            else:
                angle_caption = "双臂自然下垂" if s.scope == "bilateral" else "手臂自然下垂"
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(colors["accent"])
                painter.drawEllipse(QtCore.QPointF(sh_x + sign * 4, sh_y), 4.0, 4.0)

        if s.scope == "torso":
            angle_caption = "前屈 30–45°" if pose == "forward" else ("右侧屈 20–30°" if pose == "lateral" else "躯干直立")

        # Top-down shoulders oval + head circle
        painter.setPen(QtGui.QPen(colors["body_stroke"], 1.4))
        painter.setBrush(colors["body_fill"])
        painter.drawRoundedRect(
            QtCore.QRectF(cx - radius * 0.36, cy - 7, radius * 0.72, 14),
            7.0,
            7.0,
        )
        painter.drawEllipse(QtCore.QPointF(cx, cy - 2), 7.5, 8.5)

        # Bottom angle caption inside compass
        ui_scale = self._ui_scale()
        lbl_font = QtGui.QFont(self.font())
        lbl_font.setPointSize(int(round(9 * ui_scale)))
        lbl_font.setBold(True)
        painter.setFont(lbl_font)
        painter.setPen(colors["accent"] if pose in ("forward", "oblique", "lateral") else colors["subtext"])
        painter.drawText(
            QtCore.QRectF(rect.left() + 6, rect.bottom() - 22 * ui_scale, rect.width() - 12, 18 * ui_scale),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            angle_caption,
        )

    def _draw_countdown_gauge(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        colors: dict[str, QtGui.QColor],
    ) -> None:
        s = self._state
        ui_scale = self._ui_scale()
        _, sub_note = self._phase_badge_text()

        # Subtle highlight wash when actively sampling static hold
        if s.phase == "hold":
            wash = QtGui.QColor(colors["accent_bg"])
            wash.setAlpha(150)
            painter.setPen(QtGui.QPen(colors["accent"], 1.6 * ui_scale))
            painter.setBrush(wash)
            painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 8.0 * min(ui_scale, 1.8), 8.0 * min(ui_scale, 1.8))

        cap_font = QtGui.QFont(self.font())
        cap_font.setPointSize(int(round(8 * ui_scale)))
        painter.setFont(cap_font)
        painter.setPen(colors["accent"] if s.phase == "hold" else colors["subtext"])
        top_title = "静止采样倒计时" if s.phase == "hold" else ("准备倒计时" if s.phase in ("prepare", "delay") else "阶段状态")
        top_h = 16.0 * ui_scale
        painter.drawText(
            QtCore.QRectF(rect.left() + 8, rect.top() + 4 * ui_scale, rect.width() - 16, top_h),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            top_title,
        )

        # Circular progress ring
        ring_size = min(rect.width() - 34 * ui_scale, rect.height() - 62 * ui_scale)
        ring_size = max(54.0, ring_size)
        ring_rect = QtCore.QRectF(
            rect.center().x() - ring_size / 2.0,
            rect.top() + 27 * ui_scale,
            ring_size,
            ring_size,
        )
        stroke = max(5.0, ring_size * 0.09)
        painter.setPen(QtGui.QPen(colors["ring_track"], stroke, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring_rect)

        if s.phase in ("delay", "prepare", "hold", "validation", "tail") and s.duration_s > 0:
            frac = max(0.0, min(1.0, s.remaining_s / s.duration_s))
            span = -int(round(frac * 360 * 16))
            painter.setPen(QtGui.QPen(colors["accent"], stroke, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
            painter.drawArc(ring_rect, 90 * 16, span)
            center_text = f"{s.remaining_s:.1f}s"
        elif s.phase == "complete":
            painter.setPen(QtGui.QPen(colors["accent"], stroke))
            painter.drawEllipse(ring_rect)
            center_text = "完成"
        elif s.phase == "cancelled":
            center_text = "已停"
        else:
            center_text = f"{s.total_steps} 步" if s.total_steps else "就绪"

        num_font = QtGui.QFont("JetBrains Mono, DejaVu Sans Mono, monospace")
        num_font.setPointSize(int(round((16 if len(center_text) <= 5 else 12) * ui_scale)))
        num_font.setBold(True)
        painter.setFont(num_font)
        painter.setPen(colors["accent"] if s.phase in ("hold", "prepare", "delay", "complete") else colors["text"])
        painter.drawText(ring_rect, QtCore.Qt.AlignmentFlag.AlignCenter, center_text)

        # Explicit bottom annotation (static-hold sampling notice / packet count)
        note_text = s.sample_note or sub_note
        note_font = QtGui.QFont(self.font())
        note_font.setPointSize(int(round(8.5 * ui_scale)))
        note_font.setBold(s.phase == "hold")
        painter.setFont(note_font)
        painter.setPen(colors["accent"] if s.phase == "hold" else colors["subtext"])
        note_rect = QtCore.QRectF(rect.left() + 6, ring_rect.bottom() + 4 * ui_scale, rect.width() - 12, max(16.0, rect.bottom() - ring_rect.bottom() - 6 * ui_scale))
        nfm = QtGui.QFontMetricsF(note_font)
        elided = nfm.elidedText(note_text, QtCore.Qt.TextElideMode.ElideRight, note_rect.width())
        painter.drawText(note_rect, QtCore.Qt.AlignmentFlag.AlignCenter, elided)

    def _draw_footer(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        colors: dict[str, QtGui.QColor],
    ) -> None:
        s = self._state
        ui_scale = self._ui_scale()
        # Left: compact step progress dots
        dots_w = 0.0
        if s.total_steps > 0:
            dot_r = 4.0 * ui_scale
            spacing = 12.0 * ui_scale
            dots_w = s.total_steps * spacing + 8 * ui_scale
            y = rect.center().y()
            for i in range(s.total_steps):
                x = rect.left() + dot_r + i * spacing
                if s.phase == "complete" or (s.phase != "idle" and i < s.step_index):
                    painter.setBrush(colors["dot_done"])
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.drawEllipse(QtCore.QPointF(x, y), dot_r, dot_r)
                elif s.phase not in ("idle", "cancelled") and i == s.step_index:
                    painter.setBrush(colors["accent"])
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.drawEllipse(QtCore.QPointF(x, y), dot_r + 1.5 * ui_scale, dot_r + 1.5 * ui_scale)
                else:
                    painter.setBrush(colors["dot_idle"])
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.drawEllipse(QtCore.QPointF(x, y), max(2.0, dot_r - 0.5 * ui_scale), max(2.0, dot_r - 0.5 * ui_scale))

        # Right/Remaining: crisp keypoint reminder
        cue_font = QtGui.QFont(self.font())
        cue_font.setPointSize(int(round(9.5 * ui_scale)))
        painter.setFont(cue_font)
        fm = QtGui.QFontMetricsF(cue_font)
        cue_rect = QtCore.QRectF(rect.left() + dots_w, rect.top(), max(60.0, rect.width() - dots_w), rect.height())
        painter.setPen(colors["subtext"])
        elided = fm.elidedText(s.cue_text, QtCore.Qt.TextElideMode.ElideRight, cue_rect.width())
        painter.drawText(
            cue_rect,
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            if dots_w > 0
            else QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
