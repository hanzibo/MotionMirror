"""Presentation-only Studio inspector card layout and noise reduction helpers.

Reorganizes existing controls across the 6 workspace tabs into structured cards
and collapsible drawers while preserving widget identity, signals, and tests.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .skeleton import PARTS
from .ui_theme import set_widget_role

_PART_LABEL = {part.key: part.label for part in PARTS}


def _take_all_items(layout: QtWidgets.QLayout) -> list[QtWidgets.QLayoutItem]:
    items = []
    while layout.count():
        items.append(layout.takeAt(0))
    return items


def _move_item(item: QtWidgets.QLayoutItem, destination: QtWidgets.QLayout) -> None:
    widget = item.widget()
    if widget is not None:
        destination.addWidget(widget)
    elif item.layout() is not None:
        child = item.layout()
        child.setParent(None)
        destination.addLayout(child)
    else:
        destination.addItem(item)


def _contains(item: QtWidgets.QLayoutItem, anchor: object) -> bool:
    if anchor is None:
        return False
    if item.widget() is anchor or item.layout() is anchor:
        return True
    child = item.layout()
    return child is not None and any(
        _contains(child.itemAt(i), anchor) for i in range(child.count())
    )


class StudioCard(QtWidgets.QFrame):
    """Elevated charcoal card container with header, optional badge, and body."""

    def __init__(
        self,
        title: str,
        *,
        subtitle: str = "",
        badge_text: str = "",
        badge_role: str = "pillIdle",
        card_role: str = "card",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        set_widget_role(self, card_role)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(10, 9, 10, 10)
        outer.setSpacing(7)
        outer.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.title_label = QtWidgets.QLabel(title)
        set_widget_role(self.title_label, "cardTitle")
        header.addWidget(self.title_label, 1)

        self.badge: QtWidgets.QLabel | None = None
        if badge_text:
            badge = QtWidgets.QLabel(badge_text)
            badge.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            set_widget_role(badge, badge_role)
            header.addWidget(badge)
            self.badge = badge
        outer.addLayout(header)

        if subtitle:
            sub = QtWidgets.QLabel(subtitle)
            sub.setWordWrap(True)
            set_widget_role(sub, "cardSubtitle")
            outer.addWidget(sub)
            self.subtitle_label = sub
        else:
            self.subtitle_label = None

        self.body = QtWidgets.QVBoxLayout()
        self.body.setContentsMargins(0, 2, 0, 0)
        self.body.setSpacing(7)
        self.body.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        outer.addLayout(self.body)

    def set_badge(self, text: str, role: str) -> None:
        if self.badge is None:
            return
        if self.badge.text() != text:
            self.badge.setText(text)
        if self.badge.property("role") != role:
            set_widget_role(self.badge, role)


def _target_row(
    title: str,
    subtitle: str,
    tag_text: str,
    tag_role: str,
    button: QtWidgets.QPushButton,
) -> QtWidgets.QFrame:
    """Wrap an existing launch button inside a scannable target row."""
    row_frame = QtWidgets.QFrame()
    set_widget_role(row_frame, "targetRow")
    outer = QtWidgets.QVBoxLayout(row_frame)
    outer.setContentsMargins(8, 7, 8, 7)
    outer.setSpacing(5)
    outer.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)

    head = QtWidgets.QHBoxLayout()
    head.setContentsMargins(0, 0, 0, 0)
    head.setSpacing(6)
    name = QtWidgets.QLabel(title)
    set_widget_role(name, "targetTitle")
    head.addWidget(name, 1)
    tag = QtWidgets.QLabel(tag_text)
    tag.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    set_widget_role(tag, tag_role)
    head.addWidget(tag)
    outer.addLayout(head)

    desc = QtWidgets.QLabel(subtitle)
    desc.setWordWrap(True)
    set_widget_role(desc, "cardSubtitle")
    outer.addWidget(desc)
    outer.addWidget(button)
    return row_frame


def _make_drawer(title: str, *, expanded: bool = False) -> tuple[QtWidgets.QToolButton, QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    header = QtWidgets.QToolButton()
    header.setText(title)
    header.setCheckable(True)
    header.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    header.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding,
        QtWidgets.QSizePolicy.Policy.Fixed,
    )
    set_widget_role(header, "sectionHeader")

    body = QtWidgets.QFrame()
    set_widget_role(body, "sectionBody")
    inner = QtWidgets.QVBoxLayout(body)
    inner.setContentsMargins(10, 8, 10, 10)
    inner.setSpacing(7)
    inner.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)

    def fold(checked: bool) -> None:
        body.setVisible(checked)
        header.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow
        )

    header.toggled.connect(fold)
    header.setChecked(expanded)
    fold(expanded)
    return header, body, inner


def _organize_imu_page(window, layout: QtWidgets.QVBoxLayout) -> callable:
    items = _take_all_items(layout)
    scroll = getattr(window, "imu_assignment_scroll", None)
    hint = getattr(window, "imu_hint_label", None)
    refresh_btn = getattr(window, "imu_refresh_button", None)

    summary_card = StudioCard(
        "在线 IMU 节点概览",
        subtitle="无需一次接满 15 个部位，未绑定部位自动跟随父骨段。",
        badge_text="0 在线",
        badge_role="pillIdle",
    )
    summary_text = QtWidgets.QLabel("等待 WT901 UDP 1399 数据…")
    summary_text.setWordWrap(True)
    set_widget_role(summary_text, "inlineStatus")
    summary_card.body.addWidget(summary_text)

    # Move toolbar & refresh controls into the top card; move assignment scroll into drawer.
    drawer_header, drawer_body, drawer_inner = _make_drawer(
        "15 部位完整绑定与轴映射", expanded=False
    )
    for item in items:
        if scroll is not None and _contains(item, scroll):
            _move_item(item, drawer_inner)
        elif hint is not None and _contains(item, hint):
            full_tip = hint.text()
            hint.setToolTip(full_tip)
            hint.setText("提示：空格归零 · R 重置视角 · 悬停查看完整绑定说明（占用 UDP 1399）。")
            set_widget_role(hint, "hint")
            summary_card.body.addWidget(hint)
        elif refresh_btn is not None and _contains(item, refresh_btn):
            summary_card.body.addWidget(refresh_btn)
        else:
            _move_item(item, summary_card.body)

    layout.addWidget(summary_card)
    layout.addWidget(drawer_header)
    layout.addWidget(drawer_body)

    window.imu_summary_card = summary_card
    window.imu_binding_drawer = (drawer_header, drawer_body)

    def refresh_imu_card() -> None:
        try:
            seen = window.source.seen_devices(max_age=3.0)
        except Exception:
            seen = {}
        assigned = {
            key: dev
            for key, dev in window.engine.assignments.items()
            if dev
        }
        online_count = len(seen)
        if window.replay_mode:
            summary_card.set_badge("回放模式", "pillInfo")
        elif online_count > 0:
            summary_card.set_badge(f"{online_count} 在线", "pillOk")
        else:
            summary_card.set_badge("0 在线", "pillIdle")

        if assigned:
            lines = []
            for key, dev in assigned.items():
                label = _PART_LABEL.get(key, key)
                state = "在线" if dev in seen else ("回放" if window.replay_mode else "离线")
                lines.append(f"{label}（{dev} · {state}）")
            summary_text.setText(f"已绑定 {len(assigned)} 个部位：" + " · ".join(lines))
        elif online_count > 0:
            devs = "、".join(sorted(seen)[:4])
            more = f" 等 {online_count} 台" if online_count > 4 else ""
            summary_text.setText(f"检测到在线设备：{devs}{more}。展开下方列表分配身体部位。")
        else:
            summary_text.setText("尚未收到 WT901 UDP 1399 数据；可在纯视觉模式下继续使用。")

    refresh_imu_card()
    return refresh_imu_card


def _organize_robot_page(window, layout: QtWidgets.QVBoxLayout) -> None:
    items = _take_all_items(layout)
    x1_btn = getattr(window, "x1_preview_button", None)
    scene_btn = getattr(window, "scene_robot_button", None)
    roarm_btn = getattr(window, "roarm_sim_button", None)
    real_btn = getattr(window, "real_robot_button", None)
    gripper_btn = getattr(window, "gripper_gesture_button", None)

    sim_card = StudioCard(
        "仿真重定向目标",
        subtitle="将人体姿态实时映射到仿真机器人，支持视觉或 IMU 来源。",
        badge_text="仿真",
        badge_role="pillInfo",
    )
    hw_card = StudioCard(
        "真机受限随动控制",
        subtitle="真实硬件无位置反馈；启动前须确认安全空间与独立物理断电手段。",
        badge_text="安全门禁",
        badge_role="pillDanger",
        card_role="safetyCard",
    )
    ee_card = StudioCard(
        "手部与夹爪配置",
        subtitle="基于双侧手背与指段 IMU 映射机械手或夹爪开合。",
        badge_text="末端",
        badge_role="pillIdle",
    )

    known_rows = [
        (x1_btn, sim_card, "X1 人形双臂", "双臂逆解与碰撞监测预览", "RViz", "pillInfo"),
        (scene_btn, sim_card, "新机器人双臂场景", "全身/双臂与手指同步仿真", "CoppeliaSim", "pillInfo"),
        (roarm_btn, sim_card, "RoArm-M3 单臂", "轻量桌面机械臂单臂随动", "RViz", "pillInfo"),
        (real_btn, hw_card, "受限实机通道", "单肘 / 单臂 / 双臂限速限幅输出", "串口硬件", "pillWarn"),
        (gripper_btn, ee_card, "左右手 IMU 夹爪", "四设备开合参考采集与联动", "四设备", "pillIdle"),
    ]

    handled = set()
    for btn, card, title, desc, tag, role in known_rows:
        if btn is None:
            continue
        for item in items:
            if _contains(item, btn):
                handled.add(id(item))
                card.body.addWidget(_target_row(title, desc, tag, role, btn))
                break

    for item in items:
        if id(item) not in handled:
            _move_item(item, sim_card.body)

    layout.addWidget(sim_card)
    layout.addWidget(hw_card)
    layout.addWidget(ee_card)
    window.robot_cards = {"simulation": sim_card, "hardware": hw_card, "end_effector": ee_card}


def _organize_calibration_page(window, layout: QtWidgets.QVBoxLayout) -> None:
    items = _take_all_items(layout)
    primary_buttons = [
        getattr(window, "combined_calibration_button", None),
        getattr(window, "calibration_button", None),
        getattr(window, "bilateral_calibration_button", None),
        getattr(window, "camera_calibration_button", None),
        getattr(window, "visual_wearing_button", None),
    ]
    if window.combined_calibration_button is not None:
        set_widget_role(window.combined_calibration_button, "primary")

    manage_anchors = [
        getattr(window, "reuse_calibration_button", None),
        getattr(window, "invalidate_calibration_button", None),
    ]

    guide_card = StudioCard(
        "标定向导",
        subtitle="用于 IMU 穿戴对齐与相机／惯性外参标定；纯视觉预览使用独立中立参考。",
        badge_text="引导流程",
        badge_role="pillInfo",
    )
    manage_card = StudioCard(
        "标定复用与重置",
        subtitle="快速加载历史标定快照，或在相机／绑带移动后即时作废当前对齐。",
        badge_text="管理",
        badge_role="pillIdle",
    )
    extra_card = StudioCard(
        "高级标定与实验",
        subtitle="低频参数调节与单手原型工具。",
        badge_text="实验",
        badge_role="pillIdle",
    )

    for item in items:
        widget = item.widget()
        if isinstance(widget, QtWidgets.QLabel) and "相机标定用于视觉" in widget.text():
            widget.deleteLater()
            continue
        if any(_contains(item, btn) for btn in primary_buttons if btn is not None):
            _move_item(item, guide_card.body)
        elif any(_contains(item, btn) for btn in manage_anchors if btn is not None):
            _move_item(item, manage_card.body)
        elif isinstance(widget, QtWidgets.QPushButton) and "停用本次相机标定" in widget.text():
            set_widget_role(widget, "warning")
            _move_item(item, manage_card.body)
        else:
            _move_item(item, extra_card.body)

    layout.addWidget(guide_card)
    layout.addWidget(manage_card)
    layout.addWidget(extra_card)
    window.calibration_cards = {"guide": guide_card, "manage": manage_card, "advanced": extra_card}


def _organize_recording_page(window, layout: QtWidgets.QVBoxLayout) -> None:
    items = _take_all_items(layout)
    if getattr(window, "session_button", None) is not None:
        set_widget_role(window.session_button, "primary")
    if getattr(window, "record_schedule_status", None) is not None:
        set_widget_role(window.record_schedule_status, "inlineStatus")

    joint_card = StudioCard(
        "联合会话录制（IMU + 相机 + 视觉）",
        subtitle="完整保存原始 IMU、RGB-D 帧、视觉观测与算法快照，支持离线回放与标定对比。",
        badge_text="推荐",
        badge_role="pillInfo",
    )
    csv_card = StudioCard(
        "纯 IMU CSV 录制",
        subtitle="轻量级仅记录 WT901 原始传感器数据包，不采集相机图像。",
        badge_text="轻量",
        badge_role="pillIdle",
    )

    csv_btn = getattr(window, "record_button", None)
    for item in items:
        widget = item.widget()
        if isinstance(widget, QtWidgets.QLabel) and "联合记录原始 IMU" in widget.text():
            widget.deleteLater()
            continue
        if csv_btn is not None and _contains(item, csv_btn):
            _move_item(item, csv_card.body)
        else:
            _move_item(item, joint_card.body)

    layout.addWidget(joint_card)
    layout.addWidget(csv_card)
    window.recording_cards = {"joint": joint_card, "csv": csv_card}


def _polish_collapsible_sections(window) -> None:
    """Style existing folding section bodies as crisp studio cards and highlight key CTAs."""
    for sections_attr in ("motion_sections", "vision_sections"):
        sections = getattr(window, sections_attr, {})
        for _header, content in sections.values():
            set_widget_role(content, "sectionBody")

    for attr, role in (
        ("motion_source_status", "inlineStatus"),
        ("pose_status", "inlineStatus"),
        ("camera_status", "inlineStatus"),
        ("person_status", "inlineStatus"),
        ("live_fusion_status", "inlineStatus"),
        ("fab_start_button", "primary"),
        ("sam_release_button", "warning"),
        ("vrm_preview_button", "primary"),
    ):
        widget = getattr(window, attr, None)
        if widget is not None:
            set_widget_role(widget, role)


def enhance_inspector_pages(window, destinations: dict[str, QtWidgets.QVBoxLayout]) -> callable:
    """Apply Phase 3 card organization & noise reduction across all 6 workspace tabs.

    Returns a refresh callback to keep live inspector card badges up to date.
    """
    refresh_imu = _organize_imu_page(window, destinations["IMU设备"])
    _organize_robot_page(window, destinations["机器人"])
    _organize_calibration_page(window, destinations["标定管理"])
    _organize_recording_page(window, destinations["录制诊断"])
    _polish_collapsible_sections(window)
    return refresh_imu
