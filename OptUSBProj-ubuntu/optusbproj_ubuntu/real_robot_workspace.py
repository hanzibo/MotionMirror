"""Presentation-only grouping of existing physical control widgets.

Move the original widgets, preserving their signals and authorization gates.
No duplicate action buttons and no control/checkpoint state changes.
"""
from PySide6 import QtCore, QtWidgets
from .ui_theme import set_widget_role


def move(item, destination):
    if item.widget() is not None:
        destination.addWidget(item.widget())
    elif item.layout() is not None:
        layout = item.layout()
        layout.setParent(None)
        destination.addLayout(layout)
    else:
        destination.addItem(item)


def section(destination, title, expanded=False):
    header = QtWidgets.QToolButton()
    header.setText(title); header.setCheckable(True)
    header.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    set_widget_role(header, 'sectionHeader')
    body = QtWidgets.QFrame()
    set_widget_role(body, 'sectionBody')
    inner = QtWidgets.QVBoxLayout(body)
    inner.setContentsMargins(10, 8, 10, 10)
    inner.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
    def toggle(checked):
        body.setVisible(checked)
        header.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        # Propagate nested size changes all the way to the scroll content.
        # The groups contain layouts moved from their original parents, so a
        # deferred LayoutRequest alone can leave ancestor geometry cached.
        widget = body
        while widget is not None:
            if widget.layout() is not None:
                widget.layout().invalidate()
                widget.layout().activate()
            widget.updateGeometry()
            widget = widget.parentWidget()
    header.toggled.connect(toggle)
    header.setChecked(expanded); toggle(expanded)
    destination.addWidget(header); destination.addWidget(body)
    return header, body, inner


def compact_auto(session):
    layout = session.panel.layout()
    layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
    form = layout.takeAt(0)
    _, _, advanced = section(layout, '启动参数：倒计时 / 过渡容差 / 等待')
    move(form, advanced)
    session.panel.setTitle('倒计时启动')


def compact_end(session):
    layout = session.panel.layout()
    layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
    items = [layout.takeAt(0) for _ in range(layout.count())]
    reference_grid = next(item for item in items if item.layout() is session.gesture_grid)
    return_form = next(item for item in items if isinstance(item.layout(), QtWidgets.QFormLayout)
                       and item.layout().indexOf(session.order) >= 0)
    details = {session.capture, session.manual, session.finger_return_button}
    actions = {session.return_button, session.continuous_button, session.next_button, session.confirm_button}
    # Keep stop-signal choice, duration, confirmation and status immediately visible.
    for item in items:
        if item is reference_grid or item is return_form or item.widget() in details | actions:
            continue
        if item.widget() is session.return_label: continue
        move(item, layout)
    for pair in ((session.return_button, session.continuous_button),
                 (session.next_button, session.confirm_button)):
        row = QtWidgets.QHBoxLayout()
        for widget in pair: row.addWidget(widget)
        layout.addLayout(row)
    layout.addWidget(session.return_label)
    _, _, reference = section(layout, '停止姿态参考角')
    move(reference_grid, reference); reference.addWidget(session.capture)
    _, _, returning = section(layout, '回位参数与五指回零')
    move(return_form, returning)
    returning.addWidget(session.manual); returning.addWidget(session.finger_return_button)
    session.panel.setTitle('停止信号与回位')


def build(dialog):
    d = dialog
    root = d.content_layout
    # A resizable scroll area must refresh its content's minimum size when a
    # nested section opens. Otherwise the panel keeps its collapsed height and
    # its newly visible children paint across the next section.
    root.setSizeConstraint(QtWidgets.QLayout.SetMinAndMaxSize)
    original = [root.takeAt(0) for _ in range(root.count())]
    warning = original[0].widget()
    warning.setToolTip(warning.text())
    warning.setText('真实硬件 · 无位置反馈；仅勾选轴输出，手指单独授权。\n'
                    '确认安全空间与独立断电手段；暂停不等于物理急停。')
    set_widget_role(warning, 'safetyBanner')
    root.addWidget(warning)
    root.addWidget(d.mode_select)
    root.addWidget(d.checkpoints.panel)
    connection = next(item for item in original if item.layout() is not None
                      and item.layout().indexOf(d.port) >= 0)
    move(connection, root)
    set_widget_role(d.connect_button, 'primary')
    set_widget_role(d.disconnect_button, 'danger')
    set_widget_role(d.origin_button, 'warning')
    set_widget_role(d.stop_button, 'dangerLarge')
    set_widget_role(d.start_button, 'warning')
    if getattr(d, 'follow_button', None) is not None:
        set_widget_role(d.follow_button, 'warning')
    for readout in (d.status, d.input_label, d.start_notice):
        if readout is not None:
            set_widget_role(readout, 'inlineStatus')
    root.addWidget(d.origin_button)
    compact_auto(d.auto_start)
    root.addWidget(d.auto_start.panel)
    root.addWidget(d.stop_button)
    root.addWidget(d.status)
    compact_end(d.end_session)
    root.addWidget(d.end_session.panel)

    d.control_sections = {}
    def group(key, title):
        header, body, inner = section(root, title)
        d.control_sections[key] = (header, body)
        return inner
    manual = group('manual', '手动分步接管')
    for widget in (d.safety, d.capture_button, d.start_button, d.follow_button):manual.addWidget(widget)
    mapping = group('mapping', '关节输出、限位与同源映射')
    for widget in (d.manual, d.arm_panel, d.right_panel, d.range_label):mapping.addWidget(widget)
    diagnostics = group('diagnostics', '记录与诊断')
    for widget in (d.start_notice, d.input_label, d.runtime_recording.panel,
                   d.dry_run.panel, d.log_label):
        diagnostics.addWidget(widget)
    if d.hand_session is not None:
        fingers = group('fingers', '五指独立控制')
        fingers.addWidget(d.hand_session.panel)
    moved = {warning, d.mode_select, d.checkpoints.panel, d.origin_button, d.auto_start.panel,
             d.stop_button, d.start_notice, d.status, d.input_label, d.end_session.panel,
             d.safety, d.capture_button, d.start_button, d.manual, d.arm_panel, d.right_panel,
             d.range_label, d.runtime_recording.panel, d.dry_run.panel, d.log_label}
    if d.hand_session is not None:moved.add(d.hand_session.panel)
    for item in original:
        if item is connection or item.widget() in moved:continue
        move(item, mapping)
    root.addStretch(1)
    # QWidgetItemV2 (created by addWidget) caches height-for-width for a group
    # containing wrapped labels. After nested expansion it can keep returning
    # the collapsed height even though the group's minimum height has grown.
    # Plain QWidgetItem computes the current hint; retain all existing widgets,
    # ordering, stretch factors and alignments.
    for box in d.findChildren(QtWidgets.QBoxLayout):
        for index in range(box.count()):
            item = box.itemAt(index)
            widget = item.widget()
            if widget is None:
                continue
            stretch = box.stretch(index)
            replacement = QtWidgets.QWidgetItem(widget)
            replacement.setAlignment(item.alignment())
            box.takeAt(index)
            box.insertItem(index, replacement)
            box.setStretch(index, stretch)
