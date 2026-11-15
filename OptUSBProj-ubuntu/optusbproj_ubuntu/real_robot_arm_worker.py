"""Latest-only IK worker; independent of the serial planner's braking clock."""
import threading
import time
from PySide6.QtCore import QThread, Signal
from copy import deepcopy


class ArmIKWorker(QThread):
    ready = Signal()
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, solver, parent=None, recorder=None, *, isolated=False, coalesce=False):
        super().__init__(parent)
        self.solver = solver
        self.isolated, self.coalesce = isolated, coalesce
        self.cancelled = threading.Event()
        self.latest_result = None
        self.notification_pending = False
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.recorder = recorder
        self.sequence = 0

    def diagnose(self, event, **data):
        if self.recorder is not None:
            self.recorder.record(event, **data)

    def submit(self, side, deadline, diagnostic=None):
        with self.condition:
            if not self.stopping:
                self.sequence += 1
                replaced = self.pending is not None
                self.pending = (deepcopy(side), deadline, time.monotonic(), self.sequence, deepcopy(diagnostic))
                self.diagnose('arm_ik_submit', sequence=self.sequence, deadline=deadline,
                              replaced_pending=replaced, input_timing=diagnostic)
                self.condition.notify()

    def shutdown(self):
        with self.condition:
            self.stopping = True
            self.cancelled.set()
            self.latest_result = None
            self.pending = None
            self.condition.notify()

    def take_latest(self):
        with self.condition:
            result, self.latest_result = self.latest_result, None
            self.notification_pending = False
            return result

    def publish(self, result):
        if not self.coalesce:
            self.result.emit(result)
            return
        with self.condition:
            if self.stopping: return
            self.latest_result = result
            notify = not self.notification_pending
            self.notification_pending = True
        if notify: self.result.emit(None)

    def run(self):
        from .real_robot_process_ik import ProcessIK
        try:
            started = time.monotonic()
            if self.isolated and not isinstance(self.solver, ProcessIK):
                self.solver = ProcessIK.from_solver(self.solver, cancelled=self.cancelled)
            if isinstance(self.solver, ProcessIK): self.solver.cancelled = self.cancelled
            self.diagnose('arm_ik_ready', backend='spawn_process' if isinstance(self.solver, ProcessIK) else 'thread',
                          startup_ms=(time.monotonic()-started)*1000)
            self.ready.emit()
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.stopping or self.pending is not None)
                    if self.stopping:
                        return
                    side, deadline, submitted, sequence, diagnostic = self.pending
                    self.pending = None
                before = time.monotonic()
                if before > deadline:
                    self.diagnose('arm_ik_discard', stage='before_solve', sequence=sequence,
                                  deadline=deadline, queue_ms=(before-submitted)*1000,
                                  expired_ms=(before-deadline)*1000, input_timing=diagnostic)
                    continue
                result = self.solver.solve(side)
                after = time.monotonic()
                with self.condition:
                    if self.stopping:
                        return
                # Keep ORIGINAL input expiry, not the completion time of IK.
                if after <= deadline:
                    from .scene_pipeline import solve_pipeline
                    lineage = solve_pipeline({'pipeline': (diagnostic or {}).get('pipeline', {})}, before, after)
                    result.update(deadline=deadline, ik_ms=(after-before)*1000,
                                  timing=dict(sequence=sequence, submitted_at=submitted,
                                      queue_ms=(before-submitted)*1000, solve_finished_at=after,
                                      pipeline=lineage, input_timing=diagnostic,
                                      backend='spawn_process' if isinstance(self.solver, ProcessIK) else 'thread',
                                      process_timing=deepcopy(getattr(self.solver, 'last_solve_timing', None))))
                    self.publish(result)
                else:
                    self.diagnose('arm_ik_discard', stage='after_solve', sequence=sequence,
                                  deadline=deadline, queue_ms=(before-submitted)*1000,
                                  ik_ms=(after-before)*1000, expired_ms=(after-deadline)*1000,
                                  input_timing=diagnostic)
        except Exception as exc:
            if not self.stopping: self.failed.emit(str(exc))
        finally:
            if isinstance(self.solver, ProcessIK): self.solver.close()
