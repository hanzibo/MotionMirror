"""Presentation-only organization of existing controls; owns no acquisition state."""
from PySide6 import QtCore, QtWidgets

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


def build_workspace(window, camera_layout, camera_sections):
    main = window.centralWidget().layout()
    panel = window.body_panel
    base_layout = panel.layout()
    main.removeWidget(panel)
    workspace = QtWidgets.QWidget()
    outer = QtWidgets.QVBoxLayout(workspace)
    outer.setContentsMargins(4, 4, 4, 4)
    title = QtWidgets.QLabel('人体动捕与机器人工作台')
    title.setStyleSheet('font-size: 18px; font-weight: bold')
    outer.addWidget(title)
    public = QtWidgets.QVBoxLayout()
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
    source.addItem('纯 SAM → STL → CoppeliaSim / X1 RViz（仅仿真）', 'sam')
    source.setToolTip('纯 SAM 先在预览窗口倒计时采集下垂参考；主人体与机器人仿真共用该姿态。')
    window.motion_source_combo = source
    destinations['动捕预览'].insertWidget(0, source)
    source_status = QtWidgets.QLabel()
    source_status.setWordWrap(True)
    destinations['动捕预览'].insertWidget(1, source_status)
    window.motion_source_status = source_status
    def change_source():
        physical = getattr(window, 'real_robot_dialog', None)
        if physical is not None and (physical.busy or getattr(getattr(physical, 'auto_start', None), 'phase', 'idle') != 'idle'):
            with QtCore.QSignalBlocker(source):
                source.setCurrentIndex(source.findData(window.motion_source))
            QtWidgets.QMessageBox.information(window, '姿态来源', '请先停止真机控制，再切换姿态来源。')
            return
        scene = getattr(window, 'scene_robot_dialog', None)
        if scene is not None: scene.halt(reason='姿态来源切换，请重新启动仿真跟随')
        x1 = getattr(window, 'x1_preview_dialog', None)
        if x1 is not None: x1.stop('姿态来源切换，请重新启动 X1 预览')
        window.motion_source = source.currentData()
        if window.motion_source == 'sam': window.live_compare_checkbox.setChecked(False)
        window.live_compare_checkbox.setEnabled(window.motion_source != 'sam' and not window.replay_mode)
        window._render_dirty = True
    source.currentIndexChanged.connect(change_source)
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
    for i in range(destinations['IMU设备'].count()):
        row = destinations['IMU设备'].itemAt(i).layout()
        if row is not None:
            for j in reversed(range(row.count())):
                widget = row.itemAt(j).widget()
                if isinstance(widget, QtWidgets.QPushButton) and widget.text() == '全部归零':
                    row.removeWidget(widget)
                    destinations['动捕预览'].insertWidget(0, widget)
    # Recording must not share the camera start/stop row across pages.
    for row_index in range(destinations['视觉观测'].count()):
        row = destinations['视觉观测'].itemAt(row_index).layout()
        if row is not None:
            row.removeWidget(window.session_button)
    destinations['录制诊断'].insertWidget(0, window.session_button)
    # Keep per-part algorithms together, without duplicating their state.
    algorithms = QtWidgets.QGroupBox('IMU 逐部位算法（纯 SAM 来源下不参与驱动）')
    form = QtWidgets.QFormLayout(algorithms)
    form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
    from .skeleton import PARTS
    for part in PARTS:
        combo = window.algorithm_combos.get(part.key)
        if combo is not None:
            combo.parentWidget().layout().removeWidget(combo)
            form.addRow(part.label, combo)
    destinations['动捕预览'].addWidget(algorithms)
    note = QtWidgets.QLabel('相机标定用于视觉／惯性对齐。纯 SAM 预览使用独立视觉参考。')
    note.setWordWrap(True)
    destinations['标定管理'].insertWidget(0, note)
    note = QtWidgets.QLabel('联合记录原始 IMU、相机帧、视觉观测和配置；诊断详情可从视觉观测页打开。')
    note.setWordWrap(True)
    destinations['录制诊断'].insertWidget(0, note)
    from .ui_readability import make_readable
    for name in PAGES:
        destinations[name].setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        destinations[name].addStretch()
        make_readable(window.workspace_pages[name])
    status = QtWidgets.QLabel()
    status.setWordWrap(True)
    public.addWidget(status)
    def refresh_summary():
        camera = '运行' if window.camera_worker is not None else '停止'
        model = '驻留' if window.pose_worker is not None else '未加载'
        observation = '开启' if window.rgbd_pose_enabled.isChecked() else '暂停'
        recording = '录制中' if window.session is not None else '未录制'
        import time
        runtime = window.sam_pose_runtime
        if window.motion_source == 'sam':
            age = (time.monotonic_ns()-runtime.estimate.captured_mono_ns)/1e6 if runtime.estimate is not None else None
            detail = ('视觉观测已暂停' if not window.rgbd_pose_enabled.isChecked() else runtime.error) or ('视觉帧过期，仿真等待／停止' if age is None or age > 250 else '视觉姿态有效')
            source_status.setText('当前来源：纯 SAM · '+detail + (f' · 图像年龄 {age:.0f} ms' if age is not None else ''))
        else:
            source_status.setText('当前来源：IMU 链路。纯 SAM 预览可独立对照；切换来源会停止现有仿真跟随。')
        status.setText(f'姿态：{window.motion_source.upper()} · 相机：{camera} · 模型：{model} · 观测：{observation} · {recording}')
        status.setToolTip(window.live_fusion_status.text())
    refresh_summary()
    window.workspace_status = status
    window.workspace_status_timer = QtCore.QTimer(window)
    window.workspace_status_timer.timeout.connect(refresh_summary)
    window.workspace_status_timer.start(500)
    outer.addWidget(tabs, 1)
    window.workspace_tabs = tabs
    window.control_scroll = tabs  # Compatibility: former scroll container.
    # The render container stays alive; only its geometry changes.
    view = main.takeAt(0).widget()
    splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
    splitter.addWidget(view)
    splitter.addWidget(workspace)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 2)
    splitter.setSizes([850, 650])
    main.addWidget(splitter)
    window.workspace_splitter = splitter
