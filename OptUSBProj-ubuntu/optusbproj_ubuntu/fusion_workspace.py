"""Presentation-only organization of existing controls; owns no acquisition state."""
import json

from PySide6 import QtCore, QtWidgets
from .ui_theme import set_widget_role

PAGES = ('IMU设备', '视觉观测', '动捕预览', '标定管理', '机器人', '录制诊断')


def distribute(source, sections, destinations):
    """Move existing widgets/layouts, preserving their identity and connections."""
    items = [source.takeAt(0) for _ in range(source.count())]
    for i, item in enumerate(items):
        page = next(name for start, name in reversed(sections) if i >= start)
        target = destinations[page]
        if item.widget() is not None:
            target.addWidget(item.widget())
        elif item.layout() is not None:
            child = item.layout()
            child.setParent(None)
            target.addLayout(child)
        else:
            target.addItem(item)


def visual_filter_controls(window):
    from .visual_pose_filter import DEFAULTS, MODES, VisualPoseFilter

    path = window.settings_path.with_name('visual_pose_filter.json')
    window.visual_pose_filter = VisualPoseFilter()
    if not window.replay_mode:
        try:
            saved = json.loads(path.read_text())
            window.visual_pose_filter.configure({**DEFAULTS, **saved})
        except (OSError, ValueError, KeyError, TypeError):
            pass
    body = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(body)
    if window.replay_mode:
        layout.addWidget(QtWidgets.QLabel('回放使用录制时保存的视觉姿态。'))
        return body

    mode = QtWidgets.QComboBox()
    mode.setAccessibleName('视觉滤波方案')
    for value, label in MODES.items():
        mode.addItem(label, value)
    mode.setCurrentIndex(mode.findData(window.visual_pose_filter.selection[0]))
    layout.addWidget(mode)
    controls = {}
    for name, title, beta_unit in (
        ('rotation', '骨段旋转 One Euro', ' Hz/(rad/s)'),
        ('translation', '根节点平移 One Euro（VRM 场景移动）', ' Hz/(m/s)'),
    ):
        enabled, *values = window.visual_pose_filter.settings[name]
        group = QtWidgets.QGroupBox(title)
        group.setCheckable(True)
        group.setChecked(enabled)
        form = QtWidgets.QFormLayout(group)
        spins = []
        for label, minimum, units, value, tip in zip(
            ('最低截止', '速度响应 β', '速度截止'), (.01, 0., .01),
            (' Hz', beta_unit, ' Hz'), values,
            ('静止仍抖时可调低，代价是慢动作更容易拖尾。',
             '快速动作拖尾时可调高，代价是运动中可能保留更多抖动。',
             '起步响应慢时可调高，代价是速度估计对噪声更敏感。'),
        ):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(minimum, 100.)
            spin.setDecimals(2)
            spin.setSingleStep(.1)
            spin.setSuffix(units)
            spin.setValue(value)
            spin.setToolTip(tip)
            form.addRow(label, spin)
            spins.append(spin)
        controls[name] = group, spins
        layout.addWidget(group)
    hint = QtWidgets.QLabel('静止抖动可降低最低截止；快速动作拖尾可提高 β（悬停参数框查看权衡）。')
    hint.setToolTip('静止抖动可降低最低截止，代价是慢动作拖尾。快速动作拖尾可提高 β，代价是运动中防抖减弱。')
    hint.setWordWrap(True)
    set_widget_role(hint, 'hint')
    layout.addWidget(hint)
    gate_hint = QtWidgets.QLabel('按图像局部动作自适应防抖，适用于 SAM、InstantHMR 与 FAB。')
    gate_hint.setWordWrap(True)
    set_widget_role(gate_hint, 'hint')
    layout.addWidget(gate_hint)

    def show_mode():
        one_euro = mode.currentData() == 'one_euro'
        for group, _ in controls.values():
            group.setVisible(one_euro)
        hint.setVisible(one_euro)
        gate_hint.setVisible(mode.currentData() == 'visual_gate')

    mode.currentIndexChanged.connect(show_mode)
    show_mode()
    buttons = QtWidgets.QDialogButtonBox()
    defaults = buttons.addButton('恢复默认', QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
    apply = buttons.addButton('应用滤波配置', QtWidgets.QDialogButtonBox.ButtonRole.ApplyRole)
    layout.addWidget(buttons)

    def save():
        stage = window.visual_pose_filter
        settings = {name: (group.isChecked(), *(spin.value() for spin in spins))
                    for name, (group, spins) in controls.items()}
        settings['mode'] = mode.currentData()
        mode_changed = stage.selection[0] != settings['mode']
        rotation_changed = stage.settings['rotation'] != settings['rotation']
        if mode_changed or rotation_changed:
            physical = getattr(window, 'real_robot_dialog', None)
            if physical is not None and (
                physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle'
            ):
                QtWidgets.QMessageBox.information(window, '视觉姿态滤波', '请先停止真机控制，再应用滤波配置。')
                return
        if mode_changed and hasattr(window, '_pose_change_error'):
            error = window._pose_change_error()
            if error:
                QtWidgets.QMessageBox.information(window, '视觉姿态滤波', error)
                return
            for attr, active in (
                ('scene_robot_dialog', lambda dialog: dialog.timer.isActive()),
                ('roarm_simulation_dialog', lambda dialog: dialog.capture_at is not None or dialog.follower is not None),
            ):
                dialog = getattr(window, attr, None)
                if dialog is not None and active(dialog):
                    QtWidgets.QMessageBox.information(window, '视觉姿态滤波', '请先停止仿真随动，再切换滤波方案。')
                    return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(settings, indent=2))
            temp.replace(path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(window, '视觉姿态滤波', str(exc))
            return
        stage.configure(settings)
        if hasattr(window, 'on_visual_filter_changed'):
            window.on_visual_filter_changed()
        if mode_changed:
            window.last_pose_estimate = None
            window.sam_pose_runtime.invalidate('视觉滤波方案已切换，请重新采集参考')
            preview = getattr(window, 'sam_stl_window', None)
            if preview is not None:
                preview.cancel_capture()
                preview.status.setText('视觉滤波方案已切换，请重新采集参考')
        elif rotation_changed:
            window.sam_pose_runtime.reset()
        window.statusBar().showMessage(
            '视觉滤波方案已切换，请重新采集参考' if mode_changed else '视觉滤波配置已应用，下一帧生效', 3000)

    def restore():
        mode.setCurrentIndex(mode.findData('one_euro'))
        for name, (group, spins) in controls.items():
            enabled, *values = DEFAULTS[name]
            group.setChecked(enabled)
            for spin, value in zip(spins, values):
                spin.setValue(value)
        save()

    apply.clicked.connect(save)
    defaults.clicked.connect(restore)
    if hasattr(window, 'sync_mesh_filter_ui'):
        window.sync_mesh_filter_ui()
    return body


def collect_motion_sections(layout, groups):
    """Reparent controls into folding containers without changing their state."""
    def contains(item, anchor):
        if anchor is None:return False
        if item.widget() is anchor or item.layout() is anchor:return True
        child = item.layout()
        return child is not None and any(contains(child.itemAt(i), anchor) for i in range(child.count()))

    items = [layout.takeAt(0) for _ in range(layout.count())]
    sections = {}
    for key, title, anchors, expanded in groups:
        header = QtWidgets.QToolButton()
        header.setText(title)
        header.setCheckable(True)
        header.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        header.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        set_widget_role(header, 'sectionHeader')
        content = QtWidgets.QFrame()
        inner = QtWidgets.QVBoxLayout(content)
        inner.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        inner.setContentsMargins(10, 8, 10, 10)
        inner.setSpacing(8)
        selected = [item for item in items if anchors is None or any(contains(item, anchor) for anchor in anchors)]
        for item in selected:
            items.remove(item)
            if item.widget() is not None:inner.addWidget(item.widget())
            elif item.layout() is not None:
                child = item.layout();child.setParent(None);inner.addLayout(child)
            else:inner.addItem(item)
        def fold(checked, body=content, button=header):
            body.setVisible(checked)
            button.setArrowType(QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow)
        header.toggled.connect(fold)
        header.setChecked(expanded)
        fold(expanded)
        layout.addWidget(header)
        layout.addWidget(content)
        sections[key] = (header, content)
    assert not items, 'Unclassified motion controls'
    return sections


def build_workspace(window, camera_layout, camera_sections):
    main = window.centralWidget().layout()
    panel = window.body_panel
    base_layout = panel.layout()
    main.removeWidget(panel)
    workspace = QtWidgets.QWidget()
    outer = QtWidgets.QVBoxLayout(workspace)
    outer.setContentsMargins(6, 4, 6, 4)
    outer.setSpacing(6)
    public = QtWidgets.QVBoxLayout()
    public.setSpacing(4)
    outer.addLayout(public)
    tabs = QtWidgets.QTabWidget()
    tabs.setDocumentMode(True)
    destinations = {'公共状态': public}
    window.workspace_pages = {}
    for name in PAGES:
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        tabs.addTab(scroll, name)
        destinations[name] = layout
        window.workspace_pages[name] = content
    # Remove the former title; overview remains visible above all pages.
    title_item = base_layout.takeAt(0)
    title_item.widget().deleteLater()
    sections = [(max(0, start-1), name) for start, name in window.body_sections]
    distribute(base_layout, sections, destinations)
    distribute(camera_layout, camera_sections, destinations)
    camera_layout.parentWidget().deleteLater()
    panel.deleteLater()
    window._camera_preview_layout = destinations['视觉观测']
    def show_source_options(sam):
        for widget in window._pose_model_widgets:
            widget.setVisible(not sam)
    window.sam_source.toggled.connect(show_source_options)
    show_source_options(window.sam_source.isChecked())
    source = QtWidgets.QComboBox()
    source.addItem('IMU 链路（逐部位算法／可选视觉纠偏）', 'imu')
    source.addItem('纯视觉 → STL', 'sam')
    source.addItem('视觉骨段＋手背 IMU → STL', 'sam_hand_imu')
    source.setToolTip('先在视觉参考窗口倒计时采集下垂参考。SAM 和 FAB 支持机器人仿真。InstantHMR 支持 RoArm-M3 仿真。')
    window.motion_source_combo = source
    destinations['动捕预览'].insertWidget(0, source)
    source_status = QtWidgets.QLabel()
    source_status.setWordWrap(True)
    destinations['动捕预览'].insertWidget(1, source_status)
    window.motion_source_status = source_status
    def physical_busy():
        physical = getattr(window, 'real_robot_dialog', None)
        return physical is not None and (
            physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle')

    def change_source():
        if physical_busy():
            with QtCore.QSignalBlocker(source):
                source.setCurrentIndex(source.findData(window.motion_source))
            QtWidgets.QMessageBox.information(window, '姿态来源', '请先停止真机控制，再切换姿态来源。')
            return
        scene = getattr(window, 'scene_robot_dialog', None)
        if scene is not None: scene.halt(reason='姿态来源切换，请重新启动仿真跟随')
        x1 = getattr(window, 'x1_preview_dialog', None)
        if x1 is not None: x1.stop('姿态来源切换，请重新启动 X1 预览')
        window.motion_source = source.currentData()
        if window.motion_source in ('sam', 'sam_hand_imu'): window.live_compare_checkbox.setChecked(False)
        window.live_compare_checkbox.setEnabled(window.motion_source not in ('sam', 'sam_hand_imu') and not window.replay_mode)
        window._render_dirty = True
    source.currentIndexChanged.connect(change_source)
    hand_reference = QtWidgets.QPushButton('3 秒后采集手背 IMU 参考')
    hand_sides = QtWidgets.QComboBox()
    hand_sides.setAccessibleName('手背 IMU 参考采集范围')
    hand_sides.addItem('双侧手背', ('left', 'right'))
    hand_sides.addItem('仅左手背', ('left',))
    hand_sides.addItem('仅右手背', ('right',))
    hand_reference_row = QtWidgets.QWidget()
    hand_reference_layout = QtWidgets.QHBoxLayout(hand_reference_row)
    hand_reference_layout.setContentsMargins(0, 0, 0, 0)
    hand_reference_layout.addWidget(hand_sides)
    hand_reference_layout.addWidget(hand_reference, 1)
    hand_hint = QtWidgets.QLabel('先分配所需侧手背设备并检查轴映射；单侧采集时另一侧由视觉驱动。')
    hand_hint.setWordWrap(True)
    set_widget_role(hand_hint, 'hint')
    destinations['动捕预览'].insertWidget(2, hand_reference_row)
    destinations['动捕预览'].insertWidget(3, hand_hint)
    def capture_hands():
        if window.replay_mode: return
        if physical_busy():
            hand_hint.setText('请先停止真机控制，再采集手背参考。')
            return
        sides = hand_sides.currentData()
        scope = hand_sides.currentText()
        hand_reference.setEnabled(False)
        hand_sides.setEnabled(False)
        hand_hint.setText(f'{scope} · 请在 3 秒内自然下垂，掌心朝内，保持稳定。')
        def finish():
            try:
                if physical_busy():
                    raise ValueError('请先停止真机控制，再采集手背参考。')
                window.sam_hand_imu_runtime.capture(sides)
                hand_hint.setText(f'{scope}参考已采集。可用屈伸、侧偏和翻掌验证安装轴。')
            except ValueError as exc:
                hand_hint.setText(str(exc))
            finally:
                hand_reference.setEnabled(True)
                hand_sides.setEnabled(True)
                window._render_dirty = True
        QtCore.QTimer.singleShot(3000, window, finish)
    hand_reference.clicked.connect(capture_hands)
    twist_check = QtWidgets.QCheckBox('手背 IMU 辅助前臂扭转（实验）')
    twist_check.setChecked(window.sam_hand_imu_runtime.twist_enabled)
    window.sam_forearm_twist_checkbox = twist_check
    twist_check.setToolTip('按图像采集时刻插值 IMU，用双轴手腕模型估计前臂长轴转动。保持肘腕位置与手掌绝对朝向。切换会停止现有仿真跟随。')
    twist_status = QtWidgets.QLabel('前臂扭转补偿已启用：请采集手背参考。')
    twist_status.setWordWrap(True)
    set_widget_role(twist_status, 'inlineStatus')
    destinations['动捕预览'].insertWidget(4, twist_check)
    destinations['动捕预览'].insertWidget(5, twist_status)
    strength_row = QtWidgets.QHBoxLayout()
    strength_row.addWidget(QtWidgets.QLabel('前臂补偿比例（0–1）'))
    twist_strength = QtWidgets.QDoubleSpinBox()
    twist_strength.setRange(0., 1.); twist_strength.setSingleStep(.01)
    twist_strength.setDecimals(2); twist_strength.setValue(window.sam_hand_imu_runtime.twist_strength)
    twist_strength.setToolTip('默认 0.20：应用 20% 估计扭转；0 为不补偿，1 为完整应用。减小可减轻过度修正，但人体前臂旋转表现也会减弱。X1 的翻掌目标保留完整运动。调整会停止仿真跟随。')
    window.sam_forearm_twist_strength = twist_strength
    strength_row.addWidget(twist_strength)
    destinations['动捕预览'].insertLayout(5, strength_row)
    def toggle_twist(enabled):
        physical = getattr(window, 'real_robot_dialog', None)
        if physical is not None and (physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle'):
            with QtCore.QSignalBlocker(twist_check): twist_check.setChecked(not enabled)
            QtWidgets.QMessageBox.information(window, '前臂扭转', '请先停止真机控制，再调整融合方案。')
            return
        change_source()
        window.sam_hand_imu_runtime.set_twist_enabled(enabled)
        window._render_dirty = True
    twist_check.toggled.connect(toggle_twist)
    def change_twist_strength(value):
        physical = getattr(window, 'real_robot_dialog', None)
        if physical is not None and (physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle'):
            with QtCore.QSignalBlocker(twist_strength):
                twist_strength.setValue(window.sam_hand_imu_runtime.twist_strength)
            QtWidgets.QMessageBox.information(window, '前臂补偿比例', '请先停止真机控制，再调整融合方案。')
            return
        change_source()
        window.sam_hand_imu_runtime.set_twist_strength(value)
        window._render_dirty = True
    twist_strength.valueChanged.connect(change_twist_strength)
    response_group = QtWidgets.QGroupBox('前臂补偿响应')
    response_layout = QtWidgets.QFormLayout(response_group)
    fast_twist = QtWidgets.QCheckBox('IMU 高频传播（不等待下一帧视觉结果；关闭可对比视觉帧更新）')
    fast_twist.setChecked(window.sam_hand_imu_runtime.twist_fast)
    fast_twist.setToolTip('新视觉结果提供历史锚点，再重放后续 IMU 增量到当前。手腕接近分解奇异姿态或收包间隔超过 100 ms 时保持补偿。')
    response_layout.addRow(fast_twist)
    twist_tau = QtWidgets.QDoubleSpinBox()
    twist_tau.setRange(0., 2.); twist_tau.setDecimals(2); twist_tau.setSingleStep(.01)
    twist_tau.setValue(window.sam_hand_imu_runtime.twist_time_constant); twist_tau.setSuffix(' s')
    twist_tau.setToolTip('默认 0.02 秒。减小响应更快，但更容易抖动；0 关闭指数平滑。旧版为 0.08 秒。')
    response_layout.addRow('补偿平滑时间常数', twist_tau)
    twist_speed = QtWidgets.QDoubleSpinBox()
    twist_speed.setRange(0., 7200.); twist_speed.setDecimals(1); twist_speed.setSingleStep(.1)
    twist_speed.setValue(window.sam_hand_imu_runtime.twist_max_speed); twist_speed.setSuffix(' °/s')
    twist_speed.setToolTip('默认 720°/s，限制缩放前的完整补偿角。提高可减少快速翻掌时的追赶，但突变会更明显；0 关闭补偿限速。旧版为 180°/s。机器人自己的限速保持不变。')
    response_layout.addRow('补偿最大变化速度（0 不限制）', twist_speed)
    destinations['动捕预览'].insertWidget(6, response_group)
    window.sam_twist_fast_checkbox = fast_twist
    window.sam_twist_time_constant = twist_tau
    window.sam_twist_max_speed = twist_speed
    def change_twist_response(*_):
        runtime = window.sam_hand_imu_runtime
        physical = getattr(window, 'real_robot_dialog', None)
        if physical is not None and (physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle'):
            for widget, value in ((fast_twist, runtime.twist_fast), (twist_tau, runtime.twist_time_constant), (twist_speed, runtime.twist_max_speed)):
                with QtCore.QSignalBlocker(widget):
                    if widget is fast_twist: widget.setChecked(value)
                    else: widget.setValue(value)
            QtWidgets.QMessageBox.information(window, '补偿响应', '请先停止真机控制，再调整融合方案。')
            return
        change_source()
        runtime.set_twist_response(fast=fast_twist.isChecked(), time_constant=twist_tau.value(), max_speed=twist_speed.value())
        window._render_dirty = True
    fast_twist.toggled.connect(change_twist_response)
    twist_tau.valueChanged.connect(change_twist_response)
    twist_speed.valueChanged.connect(change_twist_response)

    share_group = QtWidgets.QGroupBox('伸直时双向上臂分担（实验；需先启用前臂补偿）')
    share_form = QtWidgets.QFormLayout(share_group)
    share_form.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    share_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
    share_hint = QtWidgets.QLabel('起始角比较缩放前的估计剩余扭转；实际分担仍乘前臂比例；不是人体真实行程。早参与方向从小角度分担，晚参与方向超过起始角后分担。右臂默认负向早参与，左臂镜像；若实际相反，请反转该侧。沿用当前手背参考，无须额外 IMU 标定。')
    share_hint.setWordWrap(True)
    share_form.addRow(share_hint)
    runtime = window.sam_hand_imu_runtime
    share_controls = {}
    for key, label in (('enabled', '启用伸直双向上臂分担（默认开启）'),
                       ('reverse_left', '反转左臂的早／晚参与方向'),
                       ('reverse_right', '反转右臂的早／晚参与方向')):
        widget = QtWidgets.QCheckBox(label)
        widget.setChecked(getattr(runtime.upper_share_config, key))
        share_controls[key] = widget
        share_form.addRow(widget)
    for key, label, maximum, suffix in (
            ('early_start_deg', '早参与方向：估计剩余角起始值（缩放前）', 170., ' °'),
            ('early_gain', '早参与方向：上臂分担比例', 1., ''),
            ('late_start_deg', '晚参与方向：估计剩余角起始值（缩放前）', 170., ' °'),
            ('late_gain', '晚参与方向：上臂分担比例', 1., ''),
            ('max_angle_deg', '每侧上臂最大附加角（非人体限位）', 90., ' °')):
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(0., maximum); widget.setSingleStep(.1)
        widget.setDecimals(1); widget.setSuffix(suffix)
        widget.setValue(getattr(runtime.upper_share_config, key))
        share_controls[key] = widget
        share_form.addRow(label, widget)
    advanced_share = QtWidgets.QGroupBox('上臂分担过渡参数')
    advanced_share_form = QtWidgets.QFormLayout(advanced_share)
    advanced_share_form.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    advanced_share_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
    for key, label, minimum, maximum, suffix in (
            ('straight_full_deg', '肘弯曲角：完全启用', 0., 89.9, ' °'),
            ('straight_off_deg', '肘弯曲角：退出分担', .1, 90., ' °'),
            ('transition_deg', '分担起始角的平滑过渡宽度', .1, 170., ' °'),
            ('time_constant_s', '分担平滑时间常数（0 关闭）', 0., 2., ' s'),
            ('max_speed_deg_s', '分担限速（0 不限制）', 0., 7200., ' °/s')):
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(minimum, maximum); widget.setSingleStep(.1)
        widget.setDecimals(2 if key == 'time_constant_s' else 1); widget.setSuffix(suffix)
        widget.setValue(getattr(runtime.upper_share_config, key))
        share_controls[key] = widget
        advanced_share_form.addRow(label, widget)
    advanced_share.hide()
    share_expand = QtWidgets.QPushButton('展开上臂分担过渡参数')
    share_expand.setCheckable(True)
    share_expand.toggled.connect(advanced_share.setVisible)
    share_expand.toggled.connect(lambda checked: share_expand.setText(
        '收起上臂分担过渡参数' if checked else '展开上臂分担过渡参数'))
    share_form.addRow(share_expand)
    share_form.addRow(advanced_share)
    window.sam_upper_share_controls = share_controls
    destinations['动捕预览'].insertWidget(7, share_group)
    def change_upper_share(*_):
        physical = getattr(window, 'real_robot_dialog', None)
        busy = physical is not None and (physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle')
        values = {key: widget.isChecked() if isinstance(widget, QtWidgets.QCheckBox) else widget.value()
                  for key, widget in share_controls.items()}
        try:
            if busy: raise ValueError('请先停止真机控制，再调整融合方案。')
            from dataclasses import replace
            replace(runtime.upper_share_config, **values).validate()
        except ValueError as exc:
            for key, widget in share_controls.items():
                with QtCore.QSignalBlocker(widget):
                    value = getattr(runtime.upper_share_config, key)
                    if isinstance(widget, QtWidgets.QCheckBox): widget.setChecked(value)
                    else: widget.setValue(value)
            QtWidgets.QMessageBox.information(window, '上臂分担', str(exc))
            return
        change_source()
        runtime.set_upper_share(**values)
        window._render_dirty = True
    for widget in share_controls.values():
        (widget.toggled if isinstance(widget, QtWidgets.QCheckBox) else widget.valueChanged).connect(change_upper_share)

    # Secondary calibration experiments remain available without filling the page.
    advanced = QtWidgets.QGroupBox('高级标定与实验')
    advanced_layout = QtWidgets.QVBoxLayout(advanced)
    for widget in (window.wearing_options_button, window.natural_hand_button,
                   window.palm_visual_button):
        destinations['标定管理'].removeWidget(widget)
        advanced_layout.addWidget(widget)
    advanced.hide()
    toggle = QtWidgets.QPushButton('展开高级标定与实验')
    toggle.setCheckable(True)
    toggle.toggled.connect(advanced.setVisible)
    toggle.toggled.connect(lambda value: toggle.setText('收起高级标定与实验' if value else '展开高级标定与实验'))
    destinations['标定管理'].addWidget(toggle)
    destinations['标定管理'].addWidget(advanced)
    # A direct zero action belongs beside its timed equivalent.
    direct_zero = None
    for i in range(destinations['IMU设备'].count()):
        row = destinations['IMU设备'].itemAt(i).layout()
        if row is not None:
            for j in reversed(range(row.count())):
                widget = row.itemAt(j).widget()
                if isinstance(widget, QtWidgets.QPushButton) and widget.text() == '全部归零':
                    row.removeWidget(widget)
                    destinations['动捕预览'].insertWidget(0, widget)
                    direct_zero = widget
    # Recording must not share the camera start/stop row across pages.
    for row_index in range(destinations['视觉观测'].count()):
        row = destinations['视觉观测'].itemAt(row_index).layout()
        if row is not None:
            row.removeWidget(window.session_button)
    destinations['录制诊断'].insertWidget(0, window.session_button)
    # Keep per-part algorithms together, without duplicating their state.
    algorithms = QtWidgets.QGroupBox('IMU 逐部位算法（纯视觉来源下不参与驱动）')
    form = QtWidgets.QFormLayout(algorithms)
    form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
    from .skeleton import PARTS
    for part in PARTS:
        combo = window.algorithm_combos.get(part.key)
        if combo is not None:
            combo.parentWidget().layout().removeWidget(combo)
            form.addRow(part.label, combo)
    destinations['动捕预览'].addWidget(algorithms)
    # Category headers only hide presentation; collapsing never toggles output,
    # resets a reference or changes any filter/compensation setting.
    from .vrm_preview import open_preview
    vrm_button = QtWidgets.QPushButton('打开 VRM 动捕预览…')
    vrm_button.clicked.connect(lambda: open_preview(window))
    window.vrm_preview_button = vrm_button
    destinations['动捕预览'].addWidget(vrm_button)
    from .studio_mesh_stage import MATERIAL_MODES
    mesh_row = QtWidgets.QHBoxLayout()
    mesh_open_button = QtWidgets.QPushButton('独立 MHR / SMPL 3D 场景…')
    mesh_open_button.setToolTip('在独立 3D 窗口中查看实时 MHR / SMPL 人体网格，支持多视角拖动与副屏展示。')
    mesh_open_button.clicked.connect(window.open_standalone_mesh_window)
    window.standalone_mesh_button = mesh_open_button
    mesh_material = QtWidgets.QComboBox()
    mesh_material.setAccessibleName('3D 网格材质模式')
    for value, label in MATERIAL_MODES:
        mesh_material.addItem(label, value)
    mesh_material.currentIndexChanged.connect(
        lambda _i: window.mesh_stage_actor.set_material_mode(mesh_material.currentData())
    )
    window.mesh_material_combo = mesh_material
    mesh_row.addWidget(mesh_open_button, 1)
    mesh_row.addWidget(mesh_material)
    destinations['动捕预览'].addLayout(mesh_row)
    mesh_world_move = QtWidgets.QCheckBox('MHR / SMPL 网格保留相机空间位移（取消则原地贴地）')
    mesh_world_move.setToolTip('默认关闭：原地居中贴合地面网格；开启后保留人体在相机坐标系中的三维移动。')
    mesh_world_move.toggled.connect(lambda checked: window.mesh_stage_actor.set_grounded(not checked))
    window.mesh_world_move_checkbox = mesh_world_move
    destinations['动捕预览'].addWidget(mesh_world_move)
    filter_controls = visual_filter_controls(window)
    destinations['动捕预览'].addWidget(filter_controls)
    window.motion_sections = collect_motion_sections(destinations['动捕预览'], [
        ('source', '姿态来源与当前状态', [source, source_status], True),
        ('preview', '人体模型预览',
         [vrm_button, window.sam_preview_button, mesh_row, mesh_world_move, window.axes_checkbox], True),
        ('visual_filter', '视觉姿态滤波', [filter_controls], False),
        ('reference', '参考采集与 IMU 中立位归零',
         [hand_reference_row, hand_hint, window.zero_delay, window.zero_countdown, direct_zero], True),
        ('forearm', '手背 IMU · 前臂扭转补偿',
         [twist_check, twist_strength, response_group, twist_status], False),
        ('upper_arm', '伸直手臂 · 上臂分担', [share_group], False),
        ('algorithms', 'IMU · 逐部位姿态算法', [algorithms], False),
        ('heading', 'IMU + 视觉 · 航偏纠正与对照', None, False),
    ])
    window.vision_sections = collect_motion_sections(destinations['视觉观测'], [
        ('camera', '相机与实时预览',
         [window.camera_source_combo, window.camera_capture_mode,
          window.rgbd_pose_enabled, window.sam_config_button, window.instant_start_button, window.fab_start_button,
          window.sam_release_button, window.pose_status,
          window.camera_preview, window.camera_preview_placeholder,
          window.detach_camera_button, window.camera_status, window.start_camera_button], True),
        ('person', '人物选择与恢复纠偏',
         [window.person_combo, window.person_auto, window.person_restore_ack,
          window.person_restore, window.person_status], False),
        ('mesh', 'SAM 网格演示',
         [window.sam_mesh_enabled, window.sam_mesh_status], False),
        ('model', '模型切换与释放',
         [window.pose_backend_combo, window.sam_source, window.sam_legacy_button], False),
        ('details', '深度预览与观测详情', None, False),
    ])
    # Detach/return must operate on the new owner layout, including its placeholder.
    window._camera_preview_layout = window.vision_sections['camera'][1].layout()
    note = QtWidgets.QLabel('相机标定用于视觉／惯性对齐。视觉预览使用独立视觉参考。')
    note.setWordWrap(True)
    destinations['标定管理'].insertWidget(0, note)
    note = QtWidgets.QLabel('联合记录原始 IMU、相机帧、视觉观测和配置；诊断详情可从视觉观测页打开。')
    note.setWordWrap(True)
    destinations['录制诊断'].insertWidget(0, note)
    from .studio_inspector import enhance_inspector_pages
    refresh_imu_card = enhance_inspector_pages(window, destinations)
    from .ui_readability import make_readable
    for name in PAGES:
        destinations[name].setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        destinations[name].addStretch()
        make_readable(window.workspace_pages[name])
    status = QtWidgets.QLabel()
    status.setWordWrap(True)
    set_widget_role(status, 'statusSummary')
    public.addWidget(status)
    def refresh_summary():
        camera = '运行' if window.camera_worker is not None else '停止'
        model = '驻留' if window.pose_worker is not None else '未加载'
        observation = '开启' if window.rgbd_pose_enabled.isChecked() else '暂停'
        recording = '录制中' if window.session is not None else '未录制'
        import time
        runtime = window.sam_pose_runtime
        if window.motion_source in ('sam', 'sam_hand_imu'):
            age = (time.monotonic_ns()-runtime.estimate.captured_mono_ns)/1e6 if runtime.estimate is not None else None
            detail = ('视觉观测已暂停' if not window.rgbd_pose_enabled.isChecked() else runtime.error) or ('视觉帧过期，仿真等待／停止' if age is None or age > 250 else '视觉姿态有效')
            if window.motion_source == 'sam_hand_imu':
                try:
                    mixed = window.sam_hand_imu_runtime
                    _, ages = mixed.preview_pose()
                    scope = ('双侧' if len(ages) == 2 else
                             '左侧' if 'left_hand' in ages else '右侧')
                    detail += f' · {scope}手背 IMU 有效 · 数据年龄 {max(ages.values()):.0f} ms'
                    twist_status.setText(('；'.join(
                        ('左' if side == 'left' else '右')+f'前臂补偿 {diag.get("angle_deg", 0):+.1f}° · '+diag['status']+
                        (f' · 上臂分担 {diag["upper_share_deg"]:+.1f}°（先验） · 阈值输入 {diag.get("upper_input_deg", 0):+.1f}° · '+('早参与' if diag.get('upper_direction') == 'early' else '晚参与')+f' · 肘弯 {diag.get("elbow_bend_deg", 0):.1f}° / 权重 {diag.get("upper_gate", 0):.2f}' if 'upper_share_deg' in diag else '')+
                        (f' · 锚点残差 {diag["residual_deg"]:.1f}°' if 'residual_deg' in diag else '')
                        for side, diag in mixed.twist_diagnostics.items()) or '等待同步视觉与 IMU')
                        if mixed.twist_enabled else '前臂扭转补偿关闭：保持第一阶段结果。')
                except ValueError as exc:
                    detail += ' · '+str(exc)
                    twist_status.setText('补偿等待：'+str(exc))
            from .rgbd_pose import MODEL_SOURCES
            vision = MODEL_SOURCES.get(window.vision_metadata.get('backend'), 'SAM')
            label = f'{vision}＋手背 IMU' if window.motion_source == 'sam_hand_imu' else f'纯 {vision}'
            source_status.setText(f'当前来源：{label} · {detail}' + (f' · 图像年龄 {age:.0f} ms' if age is not None else ''))
        else:
            source_status.setText('当前来源：IMU 链路。视觉预览可独立对照；切换来源会停止现有仿真跟随。')
        status.setText(f'姿态：{window.motion_source.upper()} · 相机：{camera} · 模型：{model} · 观测：{observation} · {recording}')
        status.setToolTip(window.live_fusion_status.text())
        if hasattr(window, 'studio_header'):
            window.studio_header.refresh()
        if hasattr(window, 'viewport_stage'):
            window.viewport_stage.refresh_footer()
        refresh_imu_card()
    window.workspace_status = status
    outer.addWidget(tabs, 1)
    window.workspace_tabs = tabs
    window.control_scroll = tabs  # Compatibility: former scroll container.
    # The render container stays alive; only its geometry changes.
    from .studio_chrome import StudioHeaderBar, ViewportStage
    view = main.takeAt(0).widget()
    viewport_stage = ViewportStage(window, view)
    header_bar = StudioHeaderBar(window)
    window.studio_header = header_bar
    window.viewport_stage = viewport_stage
    window.viewport_pip_preview = viewport_stage.pip_preview
    splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
    splitter.addWidget(viewport_stage)
    splitter.addWidget(workspace)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 2)
    splitter.setSizes([880, 620])
    shell = QtWidgets.QWidget()
    shell_layout = QtWidgets.QVBoxLayout(shell)
    shell_layout.setContentsMargins(0, 0, 0, 0)
    shell_layout.setSpacing(4)
    shell_layout.addWidget(header_bar)
    body_wrap = QtWidgets.QWidget()
    body_layout = QtWidgets.QHBoxLayout(body_wrap)
    body_layout.setContentsMargins(6, 0, 6, 4)
    body_layout.setSpacing(0)
    body_layout.addWidget(splitter)
    shell_layout.addWidget(body_wrap, 1)
    main.setContentsMargins(0, 0, 0, 0)
    main.addWidget(shell)
    window.workspace_splitter = splitter
    from .studio_layout_prefs import install_layout_persistence
    install_layout_persistence(window)
    refresh_summary()
    window.workspace_status_timer = QtCore.QTimer(window)
    window.workspace_status_timer.timeout.connect(refresh_summary)
    window.workspace_status_timer.start(500)
