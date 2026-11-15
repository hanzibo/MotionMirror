"""Physical IK diagnostics without UART access or motion authorization."""
from datetime import datetime
from pathlib import Path
import time
import uuid
from PySide6 import QtCore, QtWidgets
from .real_robot_arm_worker import ArmIKWorker
from .real_robot_protocol import encode
from .real_robot_recording import Recorder
from .real_robot_source import input_deadline, source_timing


class DryRunSession(QtCore.QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.worker = self.recorder = None
        self.signature = None
        self.stopping = False
        self.panel = QtWidgets.QGroupBox('真机 IK 只计算验证（不连接串口）')
        layout = QtWidgets.QVBoxLayout(self.panel)
        self.button = QtWidgets.QPushButton('开始 30 秒目标记录（不发送）')
        self.label = QtWidgets.QLabel('先选同源模式和姿态源；无需连接串口或确认上电姿态。')
        self.label.setWordWrap(True)
        layout.addWidget(self.button); layout.addWidget(self.label)
        self.button.clicked.connect(self.toggle)
        self.timer = QtCore.QTimer(self.panel); self.timer.setInterval(20)
        self.timer.timeout.connect(self.tick)

    @property
    def running(self): return self.worker is not None

    def toggle(self):
        if self.running: self.stop()
        else: self.start()

    def start(self):
        d = self.owner
        if self.running: return
        try:
            if not d._shared_mode() or d.connected or d.worker is not None or d.busy or d.ik_worker is not None:
                raise ValueError('请先断开串口，再选择仿真同源 IK 模式')
            from .imu_configuration import pending_setting_reason
            if reason := pending_setting_reason(d.viewer): raise ValueError(reason)
            sample, signature, payload = d._read_arm_sample()
            limits = d._limits()
            solver = d._new_shared_solver(encode([90.]*15, [0]*10), limits)
            path = (Path(__file__).resolve().parents[1] / 'recordings' / 'real_robot_dry_run' /
                    (datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:6]) / 'events.jsonl')
            self.recorder = Recorder(path)
            self.recorder.record('dry_run_started', source_kind=sample.get('source_kind','imu'),
                task_config=d._task_config(), palm_offsets={'left':d._palm_offset(),'right':d._right_offset()},
                limits=limits.as_dict() if d._bilateral_mode() else vars(limits),
                palms={'left':d.shared_palm.isChecked(), 'right':d.right_options[0].isChecked()},
                signature=repr(signature), physical_output=False,
                ik_backend='spawn_process' if d._process_backend() else 'thread')
            worker = ArmIKWorker(solver, self.panel, recorder=self.recorder,
                                 isolated=d._process_backend(), coalesce=True)
            self.stopping = False
            self.failure_reason = None
            self.worker = worker
            self.signature = signature
            self.configuration = self.configuration_snapshot()
            self.until = None
            worker.ready.connect(self.ready)
            worker.result.connect(self.result); worker.failed.connect(self.failed)
            worker.finished.connect(self.finished)
            worker.start()
            self.button.setText('停止并保存目标记录（不发送）')
            self.label.setText('后台准备 IK；尚未发送：'+str(path.parent))
            d._controls()
        except Exception as exc:
            self.label.setText(str(exc))
            if self.recorder is not None and not self.running:
                self.recorder.close(); self.recorder=None

    def ready(self):
        if self.stopping: return
        self.until = time.monotonic()+30
        self.timer.start()
        self.label.setText('只计算记录中：'+str(self.recorder.path.parent))
        self.tick()

    def configuration_snapshot(self):
        d = self.owner
        return (d._limits(), d._task_config(), d._palm_offset(), d._right_offset(),
                d.shared_palm.isChecked(), d.right_options[0].isChecked(), d._process_backend())

    def tick(self):
        if not self.running: return
        if time.monotonic() >= self.until: self.stop(); return
        d = self.owner
        try:
            sample, signature, payload = d._read_arm_sample()
            if signature != self.signature or self.configuration != self.configuration_snapshot():
                raise ValueError('姿态参考或映射配置变化，请重新记录')
            timing = source_timing(sample)
            deadline = input_deadline(sample)
            self.recorder.record('dry_run_input', deadline=deadline, timing=timing,
                                 **d._reference_log(payload))
            self.worker.submit(payload, deadline, timing)
        except Exception as exc:
            self.recorder.record('dry_run_input_rejected', reason=str(exc))
            self.failed(str(exc))

    def result(self, result):
        # This slot has no transport reference and can never publish a UART target.
        if self.worker.coalesce: result = self.worker.take_latest()
        if self.timer.isActive() and result is not None:
            now = time.monotonic()
            result['timing'].update(gui_received_at=now,
                gui_delivery_ms=(now-result['timing']['solve_finished_at'])*1000,
                expired_on_delivery=now>result['deadline'])
            self.recorder.record('dry_run_ik', **result)

    def failed(self, reason):
        self.failure_reason = reason
        if self.recorder is not None: self.recorder.record('dry_run_failure', reason=reason)
        self.label.setText('只计算记录停止：'+reason)
        self.stop()

    def stop(self):
        self.stopping = True
        self.timer.stop()
        if self.worker is not None:
            self.recorder.record('dry_run_stopped', physical_output=False)
            self.worker.shutdown()
            self.button.setEnabled(False)

    def finished(self):
        self.worker.deleteLater(); self.worker=None
        self.recorder.close()
        self.label.setText(('记录不完整：'+self.recorder.error if self.recorder.error else
                           '已保存：'+str(self.recorder.path.parent))+'；未发送运动指令')
        if self.failure_reason: self.label.setText('记录提前停止：'+self.failure_reason+'；'+self.label.text())
        self.recorder=None
        self.button.setEnabled(True); self.button.setText('开始 30 秒目标记录（不发送）')
        self.owner._controls()
        if self.owner.closing: self.owner.close()
