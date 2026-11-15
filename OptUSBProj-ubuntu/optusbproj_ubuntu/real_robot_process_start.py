"""Asynchronous process warmup and initial IK; never reserves serial output."""
from copy import deepcopy
import threading
import time
from PySide6.QtCore import QThread, Signal
from .real_robot_process_ik import ProcessIK


class InitialProcessIK(QThread):
    prepared = Signal(object)
    failed = Signal(str)

    def __init__(self, solver, pose, parent=None):
        super().__init__(parent)
        self.seed, self.pose = solver, deepcopy(pose)
        self.cancelled = threading.Event()
        self.solver = None

    def shutdown(self):
        self.cancelled.set()
        if self.solver is not None and not self.isRunning(): self.solver.close()

    def run(self):
        delivered = False
        try:
            started = time.monotonic()
            self.solver = ProcessIK.from_solver(self.seed, cancelled=self.cancelled)
            result = self.solver.solve(self.pose)
            if not self.cancelled.is_set():
                self.prepared.emit((self.solver, result, (time.monotonic()-started)*1000))
                delivered = True
        except Exception as exc:
            if not self.cancelled.is_set(): self.failed.emit(str(exc))
        finally:
            if self.solver is not None and (not delivered or self.cancelled.is_set()):
                self.solver.close()


class ProcessStartSession:
    def __init__(self, owner): self.owner = owner

    def context(self):
        d = self.owner
        return (d.worker, d.origin, d._limits(), d.mode_select.currentIndex(),
                d._task_config(), d.shared_palm.isChecked(), d.right_options[0].isChecked(),
                d._palm_offset(), d._right_offset(), d.auto_start.values(), d._process_backend())

    def begin(self, automatic):
        d = self.owner
        seed = d._new_shared_solver(d.origin, d._limits())
        worker = InitialProcessIK(seed, d.arm_capture[0], d)
        worker.context, worker.capture, worker.automatic = self.context(), d.arm_capture, automatic
        worker.prepared.connect(d._process_initial_ready)
        worker.failed.connect(d._ik_failed); worker.finished.connect(d._ik_finished)
        d.ik_worker = worker
        if automatic:
            d.auto_start.phase = 'preparing'
            d.auto_start.label.setText('独立 IK 后台预热与初始求解；尚未发送，请保持姿态。')
        d._arm_event('initial_ik_started', backend='spawn_process', physical_output=False)
        d.start_notice.setText('独立 IK 后台预热与初始求解；尚未发送，请保持姿态。')
        worker.start(); d._controls()

    def ready(self, prepared):
        # Connected to a QObject slot below through a dialog forwarding method.
        d = self.owner
        worker = d.sender()
        solver = prepared[0]
        try:
            if worker is not d.ik_worker or worker.cancelled.is_set(): return
            d._poll()
            if (d.arm_capture is not worker.capture or self.context() != worker.context
                    or not d.safety.isChecked() or not d.connected
                    or (worker.automatic and not (d.auto_start.authorized and d.auto_start.phase == 'preparing'))):
                raise ValueError('初始求解期间配置、授权或参考变化，结果已丢弃')
            d._arm_event('initial_ik_finished', backend='spawn_process', preparation_ms=prepared[2])
            d.ik_worker = None
            if worker.automatic: d.auto_start.phase = 'locking'
            d._start(automatic=worker.automatic, _prepared=prepared[:2])
            if worker.automatic:
                if d.busy:
                    d.auto_start.phase = 'transition'
                    d.auto_start.label.setText('自动平滑过渡中：保持人体姿态；等待不代表真机到位。')
                else: d.auto_start.cancel('接管启动失败，请检查启动诊断')
        except Exception as exc:
            d.auto_start.cancel(str(exc))
            d.start_notice.setText('初始 IK 未接管：'+str(exc))
            d.arm_capture = None
        finally:
            if not (d.busy and getattr(d.ik_worker, 'solver', None) is solver): solver.close()
            d._controls()
