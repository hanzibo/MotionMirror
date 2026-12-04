"""Source adapter and shared scene task options; never opens a transport."""
import math
import time
from .real_robot_shared import shared_task_config


def input_deadline(sample, now=None):
    now = time.monotonic() if now is None else now
    ages = list(sample.get('device_ages_ms', {}).values())
    visual = sample.get('source_kind') in ('sam', 'sam_hand_imu')
    hold = sample.get('source_kind') == 'sam_hand_imu' and sample.get('hold_stale_hands') is True
    if not visual and not ages:
        raise ValueError('IMU 输入缺少时间信息')
    if any(not math.isfinite(a) or a < -100 or (a > 250 and not hold) for a in ages):
        raise ValueError('IMU 输入时间无效')
    at = sample['at']
    if not math.isfinite(at) or at > now + .1:
        raise ValueError('姿态输入时间无效')
    # IMU samples use host snapshot time; visual samples keep ORIGINAL capture time.
    deadlines = [at + .25]
    if not hold:
        deadlines.extend((now if visual else at) + .25 - age/1000 for age in ages)
    return min(deadlines)


def read_visual_sample(viewer, sides, config, *, hold_stale_hands=False):
    from .sam_pose_runtime import selected_sample
    sample, signature = selected_sample(
        viewer, sides, sides,
        hold_stale_hands=hold_stale_hands,
        allow_instanthmr=True, allow_fab=True,
    )
    backend = sample.get('visual_backend')
    if backend in ('instanthmr', 'fab') and sample.get('sam_single_person') is not True:
        name = 'InstantHMR' if backend == 'instanthmr' else 'FAB'
        raise ValueError(f'{name} 缺少单人入镜校验（请更新 Studio），不能驱动真机')
    return sample, (signature, tuple(sorted(config.items())), sample.get('hold_stale_hands', False))


def source_timing(sample, now=None):
    now = time.monotonic() if now is None else now
    visual = sample.get('source_kind') in ('sam', 'sam_hand_imu')
    return dict(source_kind=sample.get('source_kind', 'imu'),
                visual_age_ms=(now-sample['at'])*1000 if visual else None,
                source_frame_ns=sample.get('source_frame_ns'),
                sam_single_person=sample.get('sam_single_person', False),
                device_ages_ms=dict(sample.get('device_ages_ms', {})),
                pipeline={**sample.get('pipeline', {}), 'snapshot_published_mono_ns': round(now*1e9)},
                fusion={k:sample[k] for k in ('hold_stale_hands', 'held_hands', 'forearm_twist_enabled', 'forearm_twist_strength',
                    'upper_arm_share_config', 'forearm_twist_response', 'forearm_twist', 'hand_time_policy')
                    if k in sample})


def task_options(dialog):
    w = dialog.task_widgets
    return shared_task_config(dict(task=w['task'].currentData(), scale=w['scale'].currentData(),
        solver_mode=w['solver_mode'].currentData(), segment_orientation=w['segment_orientation'].isChecked() and w['segment_weight'].value()>0,
        segment_weight=w['segment_weight'].value()))


def build_task_options(dialog, layout):
    from PySide6 import QtWidgets
    group = QtWidgets.QGroupBox('同源映射（与 CoppeliaSim 对齐）')
    form = QtWidgets.QFormLayout(group)
    entries = {'task': ('任务', [('肘腕位置', 'positions'), ('骨段向量', 'vectors')]),
               'scale': ('长度换算', [('上臂／前臂分别缩放', 'segments'), ('统一比例', 'uniform')]),
               'solver_mode': ('任务分配', [('臂段 → 手腕分层', 'staged'), ('六轴联合', 'joint'), ('cuRobo GPU 联合（实验；肘腕位置）', 'curobo')])}
    for key, (label, choices) in entries.items():
        widget = QtWidgets.QComboBox()
        for title, data in choices: widget.addItem(title, data)
        dialog.task_widgets[key] = widget
        form.addRow(label, widget)
        widget.currentIndexChanged.connect(dialog._invalidate_capture)
    orientation = QtWidgets.QCheckBox('骨段朝向软约束'); orientation.setChecked(True)
    weight = QtWidgets.QDoubleSpinBox(); weight.setRange(0, 1); weight.setDecimals(3)
    weight.setSingleStep(.025); weight.setValue(.15)
    dialog.task_widgets.update(segment_orientation=orientation, segment_weight=weight)
    form.addRow(orientation); form.addRow('朝向权重', weight)
    orientation.toggled.connect(dialog._invalidate_capture)
    weight.valueChanged.connect(dialog._invalidate_capture)
    copy = QtWidgets.QPushButton('复制 CoppeliaSim 映射与双手掌转向')
    dialog.task_widgets['copy'] = copy
    copy.clicked.connect(dialog._copy_task_config)
    form.addRow(copy)
    backend = QtWidgets.QComboBox()
    backend.addItem('独立进程（默认）', 'process')
    backend.addItem('原工作线程（对照）', 'thread')
    backend.setToolTip('独立进程隔离 Python IK；初次接管先后台预热，不延长输入有效期。')
    dialog.ik_backend_combo = backend
    dialog.task_widgets['backend'] = backend
    backend.currentIndexChanged.connect(dialog._invalidate_capture)
    form.addRow('IK 调度', backend)
    hold = QtWidgets.QCheckBox('IMU 断流保持掌向／视觉掉帧后自动恢复（演示）')
    hold.setToolTip('仅用于视觉＋手背 IMU（Fast SAM / InstantHMR / FAB 单人观测）。断流期间保持该侧最后手掌朝向与扭转补偿，'
                    '视觉仍驱动手臂。无有效单人观测或多人入镜时，手臂减速保持。'
                    '单人观测恢复后按随动限速和限加速度自动继续，请让原佩戴者留在画面内。')
    dialog.task_widgets['hold_stale_hands'] = hold
    hold.toggled.connect(dialog._invalidate_capture)
    form.addRow(hold)
    layout.addWidget(group)
    copy_task_options(dialog)


def copy_task_options(dialog):
    if dialog.busy or dialog.ik_worker is not None: return
    scene = getattr(dialog.viewer, 'scene_robot_dialog', None)
    if scene is None or not hasattr(scene, 'task'): return
    for key in ('task', 'scale', 'solver_mode'):
        widget = dialog.task_widgets[key]
        widget.setCurrentIndex(widget.findData(getattr(scene, key).currentData()))
    dialog.task_widgets['segment_orientation'].setChecked(scene.segment_orientation.isChecked())
    dialog.task_widgets['segment_weight'].setValue(scene.segment_weight.value())
    # Called during construction before the palm widgets exist as well.
    if hasattr(dialog, 'shared_offset'):
        dialog._copy_scene_offset(report=False)
        if hasattr(scene, 'lhand'): dialog.shared_palm.setChecked(scene.lhand.isChecked())
    if hasattr(dialog, 'right_options'):
        dialog._copy_right_offset(report=False)
        if hasattr(scene, 'rhand'): dialog.right_options[0].setChecked(scene.rhand.isChecked())
