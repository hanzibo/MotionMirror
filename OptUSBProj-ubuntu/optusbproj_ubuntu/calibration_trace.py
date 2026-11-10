"""Bounded calibration flight recorder; no camera, model or device commands."""
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import time
import uuid


@contextmanager
def trace_stage(owner, stage):
    trace = getattr(owner, '_calibration_trace', None)
    if trace is None:
        yield
        return
    started = time.monotonic()
    try:yield
    finally:trace.event('gui_stage', stage=stage, duration_ms=(time.monotonic()-started)*1000)


class CalibrationTrace:
    def __init__(self, owner):
        self.owner = owner
        self.rows = deque(maxlen=12000)
        self.lock = Lock()
        self.dropped = 0
        self.source = getattr(owner, 'source', None)
        self.previous_tick = None
        if hasattr(self.source, 'add_diagnostic_sink'):
            self.source.add_diagnostic_sink(self.append)
        owner._calibration_trace = self

    def append(self, row):
        # Parse details are redundant; retain actual socket/kernel arrival times.
        if row.get('event') in ('udp_parse', 'imu_parsed', 'udp_poll_end'):
            return
        with self.lock:
            if len(self.rows) == self.rows.maxlen:
                self.dropped += 1
            self.rows.append(dict(row))

    def event(self, event, **values):
        self.append(dict(event=event, mono_s=time.monotonic(), **values))

    def tick(self):
        now = time.monotonic()
        self.event('calibration_heartbeat', interval_ms=None if self.previous_tick is None
                   else (now-self.previous_tick)*1000)
        self.previous_tick = now

    def finish(self, dialog, reason):
        if hasattr(self.source, 'remove_diagnostic_sink'):
            self.source.remove_diagnostic_sink(self.append)
        self.owner._calibration_trace = None
        now = time.monotonic_ns()
        age = lambda obj: None if obj is None else (now-obj.captured_mono_ns)/1e6
        engine = self.owner.engine
        worker = getattr(self.owner, 'pose_worker', None)
        with self.lock:
            rows = list(self.rows)
        root = Path(__file__).resolve().parents[1]
        payload = dict(format='camera-calibration-trace-v1', reason=str(reason),
                       state=dialog.state, saved_wall_ns=time.time_ns(),
                       recording=None if dialog.recording_path is None else str(dialog.recording_path),
                       camera_age_ms=age(getattr(self.owner, 'last_rgbd_observation', None)),
                       vision_age_ms=age(getattr(self.owner, 'last_pose_estimate', None)),
                       devices={part: dict(device=device, age_ms=None if device not in getattr(engine, 'received_at', {})
                                else (now/1e9-engine.received_at[device])*1000)
                                for part, device in dialog.devices.items()},
                       sam_timing=dict(getattr(worker, 'last_timing', {})),
                       disk_free_bytes=shutil.disk_usage(root).free,
                       dropped_events=self.dropped, events=rows)
        name = time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]+'.json'
        state = Path(os.environ.get('XDG_STATE_HOME', str(Path.home()/'.local/state')))
        # ENOSPC must not hide the original reason. /tmp is tmpfs on this host.
        errors = []
        for folder in (state/'wt901/calibration_diagnostics', Path(tempfile.gettempdir())/'wt901-calibration-diagnostics'):
            try:
                folder.mkdir(parents=True, exist_ok=True)
                path = folder/name
                path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
                return str(path)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        return '诊断保存失败：'+'; '.join(errors)
