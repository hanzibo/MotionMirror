"""Latest-only mesh transport. Rendering lives in a separate Qt process."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
from threading import Condition
import time

import numpy as np
from PySide6 import QtCore


class MeshPreviewClient(QtCore.QThread):
    status = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, parent=None, *, fps=10, opacity=.65):
        super().__init__(parent)
        self.fps, self.opacity = fps, opacity
        self.condition = Condition()
        self.running = True
        self.pending = None
        self.process = None
        self.skipped = 0
        self.last_timing = {}

    def submit(self, snapshot):
        # Arrays belong to this immutable snapshot, never a reusable mmap slot.
        with self.condition:
            if not self.running:return
            if self.pending is not None:self.skipped += 1
            self.pending = snapshot
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.running = False
            self.pending = None
            self.condition.notify_all()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def run(self):
        proc = None
        try:
            root = '/dev/shm' if Path('/dev/shm').is_dir() else None
            with tempfile.TemporaryDirectory(prefix='wt901-mesh-', dir=root) as folder:
                with (Path(folder)/'stderr.log').open('w+') as log:
                    env = os.environ.copy()
                    for key in ('QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_FONTDIR','PYOPENGL_PLATFORM'):
                        env.pop(key, None)
                    # On mixed GNOME Wayland/XWayland sessions, PyOpenGL can
                    # otherwise select EGL while Qt creates a GLX context.
                    if env.get('DISPLAY'):
                        env.update(QT_QPA_PLATFORM='xcb', PYOPENGL_PLATFORM='glx')
                    proc = self.process = subprocess.Popen(
                        [sys.executable, '-u', str(Path(__file__).with_name('sam3d_mesh_view.py'))],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                        text=True, bufsize=1, env=env)
                    faces = None
                    next_send = 0.
                    while self.running:
                        if proc.poll() is not None:
                            log.seek(0)
                            raise RuntimeError('网格窗口已关闭或退出：'+log.read()[-800:])
                        with self.condition:
                            if self.pending is None or time.monotonic() < next_send:
                                self.condition.wait(.05)
                                continue
                            snapshot, self.pending = self.pending, None
                        if time.monotonic_ns()-int(snapshot['captured_mono_ns']) > 1_000_000_000:
                            self.skipped += 1
                            continue
                        # Shared RAM file; only one in flight, overwritten after ACK.
                        start = time.monotonic()
                        data = {k:v for k,v in snapshot.items() if k != 'faces'}
                        if faces is None or not np.array_equal(faces, snapshot['faces']):
                            faces = snapshot['faces']
                            data['faces'] = faces
                        data['opacity'] = self.opacity
                        path = Path(folder)/'frame.npz'
                        np.savez(path, **data)
                        proc.stdin.write(json.dumps(dict(path=str(path)))+'\n')
                        proc.stdin.flush()
                        sent = time.monotonic()
                        deadline = sent+5
                        while self.running:
                            if proc.poll() is not None:raise RuntimeError('网格显示进程退出')
                            if time.monotonic() > deadline:raise TimeoutError('网格显示超过5秒未响应；仅关闭网格显示')
                            if not select.select([proc.stdout], [], [], .1)[0]:continue
                            line = proc.stdout.readline()
                            if not line:raise RuntimeError('网格显示连接已关闭')
                            reply = json.loads(line)
                            if 'error' in reply:raise RuntimeError(reply['error'])
                            self.last_timing = dict(reply, transport_ms=(sent-start)*1000,
                                                    roundtrip_ms=(time.monotonic()-start)*1000,
                                                    skipped=self.skipped)
                            self.status.emit(f"网格独立窗口 · 绘制提交 {reply['paint_ms']:.1f} ms · 跳过 {self.skipped} 帧")
                            break
                        next_send = start+1/max(1,self.fps)
        except Exception as exc:
            if self.running:self.failed.emit(str(exc))
        finally:
            self.running = False
            if proc is not None:
                if proc.poll() is None:proc.terminate()
                try:proc.wait(timeout=1)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdin.close();proc.stdout.close()
            self.process = None
