"""WT901 motion input → RoArm-M3's simulation-only ROS 2 subprocess."""

from datetime import datetime
import json
import os
from pathlib import Path
import time
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np
from PySide6 import QtCore, QtWidgets

from .real_robot_source import input_deadline
from .roarm_retarget import (MODEL_PATH, PARK_DEG, TABLE_CLEARANCE, RoArmModel, WristFollower,
                            shoulder_relative_points)
from .sam_hand_imu import SamHandImuRuntime
from .sam_pose_runtime import selected_sample
from .scene_pipeline import solve_pipeline, visual_pipeline

HAND_LABELS = {'left': '左手背', 'right': '右手背'}
TIMING_ROOT = Path(__file__).resolve().parents[1] / 'recordings/roarm_m3_retarget'
PARK_SPEED_DEG_S = 60.


class RoArmSimulationDialog(QtWidgets.QDialog):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.hybrid = SamHandImuRuntime(viewer.sam_pose_runtime, viewer.engine)
        self.hybrid.set_twist_enabled(False)
        self.hand_reference_at = None
        self.gestures = {}
        self.last_input = None
        self.setWindowTitle('RoArm-M3 · 单臂随动仿真')
        self.resize(590, 485)
        self.root = Path(os.environ.get('WT901_ROARM_M3_ROOT', str(Path.home() / 'Work/RoArm-M3')))
        self.model = self.follower = self.signature = None
        self.current = self.capture_at = None
        self.current_at = 0.
        self.parked = False
        self.rviz_alive = False
        self.armed_source = None
        self.buffer = bytearray()
        self.stderr = ''
        self.bridge_deadline = self.park_deadline = None
        self.timing_file = self.timing_row = None
        self.timing_source = None
        self.timing_last_tick = self.timing_last_frame = self.timing_last_delivery = None
        self.process = QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._read_error)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel('仅 RViz 运动学预览'))
        options = QtWidgets.QFormLayout()
        layout.addLayout(options)
        self.source_label = QtWidgets.QLabel()
        options.addRow('当前姿态来源', self.source_label)
        self.side = QtWidgets.QComboBox()
        self.side.addItem('右臂', 'right')
        self.side.addItem('左臂', 'left')
        options.addRow('跟随哪只手臂', self.side)
        self.gain = QtWidgets.QDoubleSpinBox()
        self.gain.setRange(.10, 1.)
        self.gain.setSingleStep(.05)
        self.gain.setValue(.55)
        options.addRow('位移比例', self.gain)
        self.speed = QtWidgets.QDoubleSpinBox()
        self.speed.setRange(0., 1e9)
        self.speed.setDecimals(2)
        self.speed.setValue(60)
        self.speed.setSuffix(' °/s')
        self.speed.setToolTip('六个仿真关节共用。填 0 时随动直接使用目标角。')
        options.addRow('随动关节限速（0 不限）', self.speed)
        self.elbow = QtWidgets.QCheckBox('肘部软约束（对照）')
        options.addRow(self.elbow)
        self.timing_check = QtWidgets.QCheckBox('记录随动时序（从启动倒计时开始）')
        options.addRow(self.timing_check)
        self.timing_status = QtWidgets.QLabel()
        self.timing_status.setWordWrap(True)
        self.timing_status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        options.addRow(self.timing_status)

        hybrid_box = QtWidgets.QGroupBox('视觉＋手背 IMU')
        layout.addWidget(hybrid_box)
        hybrid_options = QtWidgets.QFormLayout(hybrid_box)
        self.hand_reference_button = QtWidgets.QPushButton('3 秒后采集所选手背参考')
        self.hand_reference_button.clicked.connect(self._hand_countdown)
        hybrid_options.addRow(self.hand_reference_button)
        self.hand_reference_status = QtWidgets.QLabel()
        self.hand_reference_status.setWordWrap(True)
        hybrid_options.addRow(self.hand_reference_status)
        self.position_mode = QtWidgets.QComboBox()
        self.position_mode.addItem('夹爪 TCP（桌面抓放）', 'tcp')
        self.position_mode.addItem('腕部随动（J4 轴心）', 'wrist_pivot')
        self.position_mode.setToolTip('腕部随动用 J1–J3 跟踪腕点，用 J4/J5 跟踪朝向。桌面下探请选夹爪 TCP。')
        self.position_mode.currentIndexChanged.connect(self._buttons)
        hybrid_options.addRow('位置锚点', self.position_mode)
        self.gripper_check = QtWidgets.QCheckBox('使用所选侧双 IMU 开合')
        gesture_config = QtWidgets.QPushButton('配置夹爪手势…')
        gesture_config.clicked.connect(viewer._show_gripper_gesture)
        hybrid_options.addRow(self.gripper_check, gesture_config)
        self.table_check = QtWidgets.QCheckBox('桌面下探辅助')
        self.table_check.toggled.connect(self._buttons)
        self.lock_xy = QtWidgets.QCheckBox('锁定当前桌面 X / Y')
        self.lock_xy.toggled.connect(self._lock_table_xy)
        hybrid_options.addRow(self.table_check, self.lock_xy)
        self.table_z = QtWidgets.QSpinBox()
        self.table_z.setRange(-200, 300)
        self.table_z.setValue(70)
        self.table_z.setSuffix(' mm')
        hybrid_options.addRow('桌面 Z（RViz world）', self.table_z)
        self.approach = QtWidgets.QSpinBox()
        self.approach.setRange(15, 120)
        self.approach.setValue(50)
        self.approach.setSuffix(' mm')
        hybrid_options.addRow('朝下区高度', self.approach)

        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        self.open_button = QtWidgets.QPushButton('启动 / 显示 RViz')
        self.open_button.clicked.connect(self.start_bridge)
        buttons.addWidget(self.open_button)
        self.start_button = QtWidgets.QPushButton('3 秒后锁定起始姿态并跟随')
        self.start_button.clicked.connect(self._countdown)
        buttons.addWidget(self.start_button)
        self.stop_button = QtWidgets.QPushButton('停止随动')
        self.stop_button.clicked.connect(lambda: self._hold('已停止 · 保持当前位置'))
        buttons.addWidget(self.stop_button)
        self.park_button = QtWidgets.QPushButton('归位到起始姿态')
        self.park_button.clicked.connect(self._return_to_park)
        buttons.addWidget(self.park_button)
        self.status = QtWidgets.QLabel('请先启动 RViz 仿真')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.readout = QtWidgets.QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        self.gripper_status = QtWidgets.QLabel()
        layout.addWidget(self.gripper_status)
        layout.addStretch()
        self.timer = QtCore.QTimer(self, interval=33)
        self.timer.timeout.connect(self._tick)
        self._buttons()

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()

    def _hand_input(self, side):
        label = HAND_LABELS[side]
        if not self.viewer.engine.assignments.get(side + '_hand'):
            raise ValueError(f'请先在「IMU 设备」为{label}分配设备')
        signature, _ = self.hybrid.signature(side)
        device, _, mode, _ = signature
        try:
            self.hybrid.check_age(side, device, time.monotonic())
        except ValueError as exc:
            raise ValueError(f'{label} IMU（{device}）没有新数据，请检查连接') from exc
        if self.viewer.engine.current_for(device, mode) is None:
            raise ValueError(f'{label} IMU（{device}）尚无有效姿态')
        return signature

    def _hand_readiness(self):
        side = self.side.currentData()
        try:
            signature = self._hand_input(side)
        except ValueError as exc:
            return False, str(exc), False
        label = HAND_LABELS[side]
        reference = self.hybrid.references.get(side)
        if reference is None:
            return False, f'{label}已在线。请先点上方按钮，采集自然下垂参考。', True
        if reference[0] != signature:
            return False, f'{label}设备、算法或轴映射已变化，请重新采集手背参考。', True
        return True, f'{label}参考已就绪 · {signature[0]}', True

    def _buttons(self):
        armed = self.capture_at is not None or self.follower is not None
        returning = self.park_deadline is not None
        busy = armed or self.hand_reference_at is not None or returning
        running = self.process.state() == QtCore.QProcess.ProcessState.Running
        hybrid = getattr(self.viewer, 'motion_source', 'imu') == 'sam_hand_imu'
        hand_ready, hand_status, can_capture = self._hand_readiness() if hybrid else (True, '', False)
        for widget in (self.side, self.gain, self.speed, self.elbow):
            widget.setEnabled(not busy)
        self.timing_check.setEnabled(not armed)
        for widget in (self.gripper_check, self.position_mode):
            widget.setEnabled(hybrid and not busy)
        table_available = hybrid and self.position_mode.currentData() == 'tcp'
        self.table_check.setEnabled(table_available and not busy)
        self.hand_reference_button.setEnabled(can_capture and not busy)
        self.hand_reference_button.setText('3 秒后重采所选手背参考' if self.side.currentData() in self.hybrid.references
                                           else '3 秒后采集所选手背参考')
        self.hand_reference_status.setVisible(hybrid)
        if self.hand_reference_at is None and hand_status != self.hand_reference_status.text():
            self.hand_reference_status.setText(hand_status)
        for widget in (self.table_z, self.approach):
            widget.setEnabled(table_available and not busy and self.table_check.isChecked())
        self.lock_xy.setEnabled(self.follower is not None and self.follower.table_z is not None)
        self.open_button.setEnabled((running and self.bridge_deadline is None)
                                    or self.process.state() == QtCore.QProcess.ProcessState.NotRunning)
        self.start_button.setEnabled(running and self.parked and not busy and hand_ready)
        self.stop_button.setEnabled(busy)
        self.park_button.setEnabled(running and self.bridge_deadline is None and not returning)
        source = self.viewer.motion_source
        from .rgbd_pose import MODEL_SOURCES
        model = MODEL_SOURCES.get(self._visual_backend(), 'SAM')
        self.source_label.setText({
            'sam': f'纯 {model}', 'sam_hand_imu': f'{model}＋手背 IMU', 'imu': 'IMU 链路',
        }.get(source, '未知'))

    def _visual_backend(self):
        backend = self.viewer.vision_metadata.get('backend')
        return backend if backend in ('instanthmr', 'fab') else 'sam3d'

    def _wrist_pivot(self):
        return self.armed_source == 'sam_hand_imu' and self.position_mode.currentData() == 'wrist_pivot'

    def start_bridge(self, _checked=False, *, show_rviz=True):
        if self.process.state() == QtCore.QProcess.ProcessState.Running:
            if show_rviz:
                self._send(view=True)
            return
        try:
            self.model = RoArmModel(self.root / MODEL_PATH)
            if not (self.root / 'app/ros_bridge.py').is_file():
                raise ValueError(f'找不到仿真桥，请检查 {self.root}')
        except (OSError, ET.ParseError, KeyError, ValueError) as exc:
            self.status.setText(f'加载仿真模型失败 · {exc}')
            return
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'LD_LIBRARY_PATH', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV',
                    'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QML2_IMPORT_PATH'):
            env.remove(key)
        env.insert('PATH', '/usr/bin:/bin:/opt/ros/lyrical/bin')
        env.insert('ROS_DOMAIN_ID', '184')
        env.insert('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(self.root))
        args = ['-c', 'source /opt/ros/lyrical/setup.bash && exec /usr/bin/python3 -u app/ros_bridge.py "$@"',
                'roarm-simulation']
        if not show_rviz:
            args.append('--no-rviz')
        self.buffer.clear()
        self.stderr = ''
        self.status.setText('正在启动 ROS 2 仿真…')
        self.bridge_deadline = time.monotonic() + 12.
        self.process.start('/bin/bash', args)
        self.timer.start()
        self._buttons()

    def _send(self, **message):
        if self.process.state() == QtCore.QProcess.ProcessState.Running:
            self.process.write((json.dumps(message, allow_nan=False) + '\n').encode())

    def _read_error(self):
        self.stderr = (self.stderr + bytes(self.process.readAllStandardError()).decode(errors='replace'))[-2000:]

    def _read(self):
        self.buffer.extend(bytes(self.process.readAllStandardOutput()))
        while b'\n' in self.buffer:
            line, _, self.buffer = self.buffer.partition(b'\n')
            try:
                data = json.loads(line)
            except ValueError:
                self._hold('已保持 · 仿真桥返回格式错误')
                continue
            if data['event'] == 'ready':
                self.bridge_deadline = None
                self._return_to_park()
            elif data['event'] == 'state':
                self.current = np.asarray(data['current'], dtype=float)
                self.current_at = time.monotonic()
                self.rviz_alive = data['rviz_alive']
                if (self.park_deadline is not None and not data['paused']
                        and np.allclose(data['target'], PARK_DEG, atol=.1, rtol=0.)
                        and np.allclose(self.current, PARK_DEG, atol=.1, rtol=0.)):
                    self.park_deadline = None
                    self.parked = True
                    self.status.setText('已就绪 · 摆好参考姿势后开始采集')
                tcp = ' / '.join(f'{value*1000:.0f}' for value in data['tcp'])
                view = 'RViz 已打开' if self.rviz_alive else 'RViz 未打开'
                self.readout.setText(f'{view} · 夹爪中心 X / Y / Z（mm） · {tcp}')
            elif data['event'] == 'error':
                self._hold(f'仿真桥拒绝目标 · {data["message"]}')
        self._buttons()

    def _finished(self, _code, _status):
        self._end_timing('bridge_exit', exit_code=_code)
        self.parked = False
        self.bridge_deadline = self.park_deadline = None
        self.rviz_alive = False
        self.current = self.capture_at = self.follower = None
        self.signature = self.last_input = None
        self.lock_xy.setChecked(False)
        reason = self.stderr.strip().splitlines()
        self.status.setText(f'仿真桥已退出 · {reason[-1]}' if reason else '仿真桥已退出')
        self.readout.clear()
        self._buttons()

    def _process_error(self, _error):
        self._write_timing('bridge_error', reason=self.process.errorString())
        self.status.setText(f'仿真桥进程异常 · {self.process.errorString()}')
        self._buttons()

    def _countdown(self):
        if not self.parked or self.capture_at is not None or self.follower is not None or self.hand_reference_at is not None:
            return
        source = getattr(self.viewer, 'motion_source', 'imu')
        if source == 'sam_hand_imu':
            ready, reason, _ = self._hand_readiness()
            if not ready:
                self.status.setText(reason)
                self._buttons()
                return
        self.capture_at = time.monotonic() + 3.
        self.armed_source = source
        if self.timing_check.isChecked():
            self._start_timing()
        self.status.setText('随动启动 · 请保持起始姿势 · 3 秒')
        self._buttons()

    def _hand_countdown(self):
        if not self.hand_reference_button.isEnabled():
            return
        self.hand_reference_at = time.monotonic() + 3.
        self.hand_reference_status.setText('手背参考采集 · 自然下垂、掌心朝内 · 3 秒')
        self._buttons()

    def _lock_table_xy(self, enabled):
        if self.follower is not None:
            self.follower.locked_xy = (self.model.geometry(np.deg2rad(self.current))[1][:2] if enabled else None)
            self.last_input = None

    def receive_gesture(self, side, data):
        self.gestures[side] = data

    def _gripper_angle(self, side, now):
        if not self.gripper_check.isChecked() or self.armed_source != 'sam_hand_imu':
            self.gripper_status.clear()
            return None
        gesture = self.gestures.get(side, {})
        signature = gesture.get('signature', ())
        hand_id = self.viewer.engine.assignments.get(side + '_hand')
        if (len(signature) == 3 and signature[0] == hand_id and signature[1] and signature[1] != hand_id
                and gesture.get('valid') and -.1 <= now - gesture.get('stamp', 0.) <= .25):
            self.gripper_status.setText('夹爪手势 · 闭合' if gesture['state'] else '夹爪手势 · 张开')
            return self.model.gripper_limits[0 if gesture['state'] else 1]
        self.gripper_status.setText('夹爪保持 · 检查同侧手背 ID、指部 IMU 和开合标定')
        return np.deg2rad(self.current[5])

    def _hold(self, reason):
        self.park_deadline = None
        self.capture_at = self.follower = self.signature = self.last_input = self.hand_reference_at = None
        self.lock_xy.setChecked(False)
        self.gripper_status.clear()
        self._send(paused=True)
        self._end_timing('stop', reason=reason, tick=self.timing_row)
        self.status.setText(reason)
        self._buttons()

    def _return_to_park(self):
        if (self.process.state() != QtCore.QProcess.ProcessState.Running
                or self.bridge_deadline is not None or self.park_deadline is not None):
            return
        self.parked = False
        self._hold('正在归位 · 移动到仿真起始姿态…')
        self.park_deadline = time.monotonic() + 12.
        self._send(target=PARK_DEG, speed=PARK_SPEED_DEG_S, paused=False)
        self._buttons()

    def _start_timing(self):
        try:
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
            path = TIMING_ROOT / f'{stamp}-{uuid4().hex[:6]}' / 'timing.jsonl'
            path.parent.mkdir(parents=True)
            self.timing_file = path.open('x', encoding='utf-8')
        except OSError as exc:
            self.timing_status.setText(f'时序记录无法启动 · {exc}')
            return
        self.timing_last_tick = self.timing_last_frame = self.timing_last_delivery = None
        self.timing_status.setText(f'正在记录 · {path}')
        source = self.viewer.source
        trace_available = hasattr(source, 'add_diagnostic_sink')
        side = self.side.currentData()
        self._write_timing('countdown_start', source=self.armed_source, side=self.side.currentData(),
                           visual_backend=self._visual_backend() if self.armed_source in ('sam', 'sam_hand_imu') else None,
                           position_anchor='wrist_pivot' if self._wrist_pivot() else 'tcp',
                           countdown_end_mono_s=self.capture_at, timer_interval_ms=self.timer.interval(),
                           input_age_limit_ms=250, follow_speed_deg_s=self.speed.value(),
                           table_enabled=self.table_check.isEnabled()
                           and self.table_check.isChecked(), acquisition_trace=trace_available,
                           hand_device=self.viewer.engine.assignments.get(side + '_hand'),
                           udp_endpoints=source.seen_endpoints() if trace_available else {})
        if self.timing_file is not None and trace_available:
            self.timing_source = source
            source.add_diagnostic_sink(self._write_timing_row)

    def _write_timing(self, event, **fields):
        self._write_timing_row(dict(event=event, mono_s=time.monotonic(), **fields))

    def _write_timing_row(self, row):
        if self.timing_file is None:
            return
        try:
            self.timing_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        except (OSError, ValueError, TypeError) as exc:
            self._close_timing()
            self.timing_status.setText(f'时序记录写入失败 · {exc}')

    def _close_timing(self):
        if self.timing_source is not None:
            self.timing_source.remove_diagnostic_sink(self._write_timing_row)
            self.timing_source = None
        stream, self.timing_file = self.timing_file, None
        try:
            stream.close()
        except OSError as exc:
            self.timing_status.setText(f'时序记录保存失败 · {exc}')
        else:
            self.timing_status.setText(f'时序已保存 · {stream.name}')

    def _end_timing(self, event, **fields):
        self._write_timing(event, **fields)
        if self.timing_file is not None:
            self._close_timing()

    def _timing_snapshot(self, now):
        row = {'phase': 'countdown' if self.capture_at is not None else 'follow',
               'stage': 'timer', 'tick_mono_s': now,
               'tick_gap_ms': (now - self.timing_last_tick) * 1000 if self.timing_last_tick is not None else None,
               'bridge_age_ms': (now - self.current_at) * 1000 if self.current is not None else None}
        self.timing_last_tick = now
        if self.armed_source in ('sam', 'sam_hand_imu'):
            visual = self.viewer.sam_pose_runtime
            row.update(sam_error=visual.error, sam_unavailable=visual.unavailable_frame)
            if visual.estimate is not None:
                stamp = visual.estimate.captured_mono_ns
                pipeline = visual_pipeline(visual.estimate, visual.mapping_timing)
                if stamp != self.timing_last_frame:
                    row['sam_capture_gap_ms'] = ((stamp - self.timing_last_frame) / 1e6
                                                 if self.timing_last_frame is not None else None)
                    self.timing_last_frame = stamp
                    delivery = pipeline.get('gui_consumed_mono_ns')
                    if delivery is not None and self.timing_last_delivery is not None:
                        row['sam_gui_delivery_gap_ms'] = (delivery - self.timing_last_delivery) / 1e6
                    self.timing_last_delivery = delivery
                row.update(sam_age_ms=(now - stamp / 1e9) * 1000, pipeline=pipeline)
        if self.armed_source == 'sam_hand_imu':
            engine = self.viewer.engine
            device = engine.assignments.get(self.side.currentData() + '_hand')
            received = engine.received_at.get(device)
            history = engine.orientation_history.get(device, ())
            row.update(hand_device=device, hand_received_mono_s=received,
                       hand_age_ms=(now - received) * 1000 if received is not None else None,
                       hand_packet_gap_ms=(history[-1][0] - history[-2][0]) * 1000 if len(history) >= 2 else None)
        return row

    def _tick(self):
        if self.timing_file is None:
            self._step()
            return
        started = time.monotonic()
        try:
            row = self.timing_row = self._timing_snapshot(started)
        except (AttributeError, TypeError, ValueError) as exc:
            self._end_timing('diagnostic_error', reason=str(exc))
            self.timing_status.setText(f'时序记录中止 · {exc}')
            self._step()
            return
        try:
            self._step(row)
        finally:
            self.timing_row = None
        self._write_timing('tick', tick_ms=(time.monotonic() - started) * 1000, **row)

    def _step(self, timing=None):
        self._buttons()
        now = time.monotonic()
        if self.hand_reference_at is not None:
            left = self.hand_reference_at - now
            if left > 0.:
                self.hand_reference_status.setText(f'手背参考采集 · 自然下垂、掌心朝内 · {left:.1f} 秒')
            else:
                self.hand_reference_at = None
                try:
                    side = self.side.currentData()
                    self._hand_input(side)
                    self.hybrid.capture((side,), now)
                    hint = '可点击下方按钮开始随动' if self.parked else '请启动 RViz'
                    self.status.setText(f'手背参考已采集 · {hint}')
                except ValueError as exc:
                    self.status.setText(f'手背参考采集失败 · {exc}')
                self._buttons()
            return
        if self.process.state() == QtCore.QProcess.ProcessState.NotRunning:
            return
        if self.bridge_deadline is not None and now > self.bridge_deadline:
            self.status.setText('仿真桥启动超时')
            self.process.terminate()
            return
        if self.park_deadline is not None:
            if now > self.park_deadline:
                self._hold('已保持 · 归位超时，可再次点击「归位到起始姿态」。')
            return
        if ((self.capture_at is not None or self.follower is not None)
                and self.armed_source != getattr(self.viewer, 'motion_source', 'imu')):
            self._hold('已保持 · 姿态来源已切换，请重新采集参考。')
            return
        if self.follower is None:
            if self.capture_at is None:
                return
            if self.capture_at > now:
                self.status.setText(f'随动启动 · 请保持起始姿势 · {self.capture_at - now:.1f} 秒')
                return
        try:
            if timing is not None:
                timing['stage'] = 'bridge_check'
            if self.current is None or now - self.current_at > .5:
                raise ValueError('仿真关节状态超时')
            side = self.side.currentData()
            hybrid = self.armed_source == 'sam_hand_imu'
            if timing is not None:
                timing['stage'] = 'sample'
                timing['sample_started_mono_s'] = time.monotonic()
            if hybrid:
                sample, signature = self.hybrid.sample((side,), (side,), now=now, allow_instanthmr=True, allow_fab=True)
            elif self.armed_source == 'sam':
                sample, signature = self.viewer.sam_pose_runtime.sample(
                    (side,), (), now=now, allow_instanthmr=True, allow_fab=True)
            else:
                sample, signature = selected_sample(
                    self.viewer, (side,), (), allow_instanthmr=True, allow_fab=True,
                )
            deadline_base = time.monotonic()
            deadline = input_deadline(sample, now=deadline_base)
            checked = time.monotonic()
            if timing is not None:
                ages = sample.get('device_ages_ms', {})
                deadlines = {sample.get('source_kind', 'imu') + ':sample': sample['at'] + .25}
                base = deadline_base if sample.get('source_kind') in ('sam', 'sam_hand_imu') else sample['at']
                deadlines.update({f'imu:{part}': base + .25 - age / 1000 for part, age in ages.items()})
                timing.update(stage='before_ik', sample_at_mono_s=sample['at'],
                              input_device_ages_ms=ages, deadline_source=min(deadlines, key=deadlines.get),
                              pipeline=sample.get('pipeline', timing.get('pipeline')),
                              deadline_mono_s=deadline, remaining_before_ik_ms=(deadline - checked) * 1000)
            if checked >= deadline:
                raise ValueError('姿态输入已过期')
            payload = sample['sides'][side]
            points = shoulder_relative_points(payload)
            hand = payload['hand'] if hybrid else None
            if timing is not None:
                timing.update(human_elbow_relative_m=points[0].tolist(),
                              human_wrist_relative_m=points[1].tolist(),
                              hand_rotation=hand.tolist() if hand is not None else None,
                              current_joints_deg=self.current.tolist())
            if self.follower is None:
                if timing is not None:
                    timing['stage'] = 'capture_reference'
                wrist_pivot = self._wrist_pivot()
                table_z = (self.table_z.value() / 1000.
                           if hybrid and not wrist_pivot and self.table_check.isChecked() else None)
                if table_z is not None:
                    self.model.load_table_geometry()
                    if self.model.minimum_height(np.deg2rad(self.current)) < table_z + TABLE_CLEARANCE:
                        raise ValueError('当前模拟姿态低于桌面净空，请检查桌面 Z')
                self.follower = WristFollower(self.model, points, self.current, self.gain.value(),
                                              elbow_weight=.25 if self.elbow.isChecked() else 0.,
                                              hand_reference=hand, table_z=table_z,
                                              approach_height=self.approach.value() / 1000.,
                                              wrist_pivot=wrist_pivot)
                self.signature = signature
                self.capture_at = None
                self._send(target=self.current.tolist(), speed=self.speed.value(), paused=False)
                if timing is not None:
                    timing['stage'] = 'reference_ready'
                self.status.setText('跟随中 · 参考姿态已采集')
                return
            if signature != self.signature:
                raise ValueError('姿态来源或标定已变化')
            gripper = self._gripper_angle(side, now)
            key = (points.tobytes(), hand.tobytes() if hybrid else None, gripper)
            if key == self.last_input and (not self.follower.aligning or self.follower.hold_reason):
                if timing is not None:
                    timing['stage'] = 'unchanged_input'
                return
            if timing is not None:
                timing['stage'] = 'ik'
                ik_started = time.monotonic()
            joints, target, error = self.follower.solve(points, hand=hand, gripper=gripper, current=self.current)
            held = bool(self.follower.hold_reason)
            checked = time.monotonic()
            if checked < deadline:
                self._send(target=joints, paused=held)
            if timing is not None:
                stage = 'after_ik' if checked >= deadline else ('table_hold' if held else 'target_sent')
                timing.update(stage=stage, ik_ms=(checked - ik_started) * 1000,
                              remaining_after_ik_ms=(deadline - checked) * 1000,
                              pipeline=solve_pipeline(sample, ik_started, checked),
                              position_target_m=target.tolist(), position_error_m=error,
                              approach_error_deg=(float(np.rad2deg(self.follower.tilt_error))
                                                  if self.follower.tilt_error is not None else None),
                              target_joints_deg=joints,
                              hold_reason=self.follower.hold_reason)
            if checked >= deadline:
                raise ValueError('姿态输入已过期')
            self.last_input = key
            if held:
                self.status.setText('已保持 · ' + self.follower.hold_reason)
                return
            notice = ' · 接近可达边界' if error > .025 else ''
            if hybrid:
                notice = f' · 朝向偏差 {np.rad2deg(self.follower.tilt_error):.1f}°' + notice
            if self.follower.aligning:
                notice += ' · 正在定向，对准后继续下降'
            anchor = 'J4 轴心' if self.follower.wrist_pivot else 'TCP'
            self.status.setText(f'跟随中 · {anchor}位置残差 {error*1000:.1f} mm{notice}')
        except (ValueError, KeyError, OSError) as exc:
            if timing is not None:
                timing['error_type'] = type(exc).__name__
            self._hold(f'已保持 · {exc}。准备好后重新采集参考。')

    def done(self, result):
        self.timer.stop()
        self.hand_reference_at = None
        self._end_timing('window_closed')
        if self.process.state() != QtCore.QProcess.ProcessState.NotRunning:
            self._send(quit=True)
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(2500):
                self.process.terminate()
                if not self.process.waitForFinished(3500):
                    self.process.kill()
                    self.process.waitForFinished(500)
        super().done(result)
