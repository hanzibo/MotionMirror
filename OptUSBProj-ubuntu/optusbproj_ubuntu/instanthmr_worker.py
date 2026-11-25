"""InstantHMR's resident JSONL bridge for visual preview."""
import base64
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np

from .rgbd_pose import INDICES, camera_matrix, distortion_coefficients
from .sam3d_observation import observation_from_pose
from .sam3d_transport import Undistorter
from .sam3d_worker import SAM3DWorker

FORMAT = 'instanthmr-mhr127-camera-v1'
ONE_EURO_PROTOCOL = 'instanthmr-one-euro-v1'
FIELDS = {'pred_joint_coords': (127, 3), 'pred_global_rots': (127, 3, 3),
          'pred_keypoints_3d': (70, 3), 'pred_keypoints_2d': (70, 2), 'pred_cam_t': (3,)}


def load_pose(path):
    with np.load(path, allow_pickle=False) as data:
        pose = {name: data[name] for name in FIELDS}
    for name, shape in FIELDS.items():
        if pose[name].shape != shape or not np.isfinite(pose[name]).all():
            raise ValueError(f'InstantHMR 骨骼字段无效：{name}')
    rotations = pose['pred_global_rots']
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3) or np.any(
            np.linalg.det(rotations) < .99):
        raise ValueError('InstantHMR 骨骼旋转矩阵无效')
    # The shared retargeting adapter expects native MHR global rotations.
    # InstantHMR flips the global Y/Z axes, leaving the local basis intact.
    pose['pred_global_rots'] = rotations * np.array([1, -1, -1])[:, None]
    return pose


class InstantHMRWorker(SAM3DWorker):
    def __init__(self, parent=None, *, settings, **kwargs):
        super().__init__(parent, settings=settings, **kwargs)
        config = settings['config']
        self.one_euro = config.get('one_euro', {})
        self.filter_enabled = any(value is not False for value in self.one_euro.values())
        self.stream_id = uuid.uuid4().hex
        self.stream_started_ns = 0

    def reset_input_stream(self):
        with self._condition:
            self.stream_id = uuid.uuid4().hex
            self.stream_started_ns = time.monotonic_ns()
            self._input = self._result = None

    def run(self):
        studio = Path(self.settings['studio'])
        command = [sys.executable, '-u', str(studio / 'studio_paths.py'),
                   '--launch', 'instanthmr', '--fit', '2', '--device', 'tensorrt']
        events = queue.Queue()
        logs = deque(maxlen=12)
        proc = reader = None
        try:
            import cv2

            self.status.emit('正在加载 InstantHMR Medium 288 / fit 2 / TensorRT…')
            proc = self.process = subprocess.Popen(
                command, cwd=studio, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                bufsize=1, start_new_session=True)

            def read_events():
                for line in proc.stdout:
                    if line.startswith('@@INSTANT '):
                        try:
                            events.put(json.loads(line[len('@@INSTANT '):]))
                        except ValueError:
                            logs.append(line.rstrip())
                    else:
                        logs.append(line.rstrip())

            reader = threading.Thread(target=read_events, daemon=True)
            reader.start()

            def receive(timeout, job=None):
                deadline = time.monotonic() + timeout
                while self._running and time.monotonic() < deadline:
                    try:
                        event = events.get(timeout=.1)
                    except queue.Empty:
                        if proc.poll() is not None:
                            raise RuntimeError('工作进程已退出\n' + '\n'.join(logs))
                        continue
                    kind = event.get('type')
                    if kind == 'fatal':
                        raise RuntimeError(event.get('message', '工作进程启动失败'))
                    if kind == 'stage':
                        self.status.emit(event.get('message', 'InstantHMR 加载中'))
                    if job is None and kind == 'ready':
                        return event
                    if job is not None and event.get('job') == job and kind in ('result', 'empty', 'error'):
                        return event
                if self._running:
                    raise TimeoutError('等待 InstantHMR 回报超时')
                return None

            ready = receive(600)
            if ready is None:
                return
            if ready.get('capabilities', {}).get('include_mhr127') is not True:
                raise RuntimeError('当前 Studio 版本缺少 MHR127 输出能力')
            if self.filter_enabled and ready['capabilities'].get('one_euro') != ONE_EURO_PROTOCOL:
                raise RuntimeError('当前 Studio 版本缺少 InstantHMR One Euro 协议。请更新 Studio 或关闭滤波。')
            self.status.emit('InstantHMR 已就绪；等待相机和人体入镜')
            undistorter = Undistorter()
            with tempfile.TemporaryDirectory(prefix='wt901-instanthmr-') as folder:
                self._stream(proc, receive, Path(folder), undistorter, cv2)
        except Exception as exc:
            if self._running:
                self.error.emit(f'InstantHMR：{exc}')
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if reader is not None:
                    reader.join(timeout=2)
                proc.stdin.close()
                proc.stdout.close()
            self.process = None

    def _stream(self, proc, receive, folder, undistorter, cv2):
        index = 0
        while self._running:
            with self._condition:
                while self._running and self._input is None:
                    if proc.poll() is not None:
                        raise RuntimeError('工作进程已退出')
                    self._condition.wait(.2)
                if not self._running:
                    return
                frame, self._input = self._input, None
                epoch = self.vision_epoch
                stream_id = self.stream_id
                if frame.captured_mono_ns < self.stream_started_ns:
                    continue
            if time.monotonic_ns() - frame.captured_mono_ns > 500_000_000:
                continue
            index += 1
            job = str(index)
            intrinsic = frame.calibration['color_intrinsic']
            k = camera_matrix(intrinsic)
            distortion = distortion_coefficients(frame.calibration['color_distortion'])
            rgb = undistorter.apply(frame.frame_rgb, k, distortion)
            ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError('RGB 编码失败')
            path = folder / 'person_00.npz'
            path.unlink(missing_ok=True)
            request = dict(type='stream', job=job, output=str(folder), include_mhr127=True,
                           jpeg=base64.b64encode(jpeg).decode('ascii'), focal=float(k[0, 0]),
                           focal_source='calibrated_fx')
            if self.filter_enabled:
                request.update(one_euro=self.one_euro, stream_id=stream_id,
                               timestamp_s=frame.captured_mono_ns / 1e9)
            sent = time.monotonic_ns()
            proc.stdin.write(json.dumps(request) + '\n')
            proc.stdin.flush()
            event = receive(30, job)
            if event is None:
                return
            try:
                if event['type'] != 'result':
                    raise ValueError(event.get('message', '未检测到人体'))
                report = event['report']
                if report.get('mhr127_format') != FORMAT:
                    raise ValueError('MHR127 输出格式不匹配')
                if (report['image_height'], report['image_width']) != rgb.shape[:2]:
                    raise ValueError('回传与输入图像尺寸不一致')
                if self.filter_enabled:
                    active = report['one_euro']
                    if (active['stream_id'] != stream_id or active['timestamp_source'] != 'capture'
                            or any(active[key] != params for key, params in self.one_euro.items())):
                        raise ValueError('InstantHMR 实际滤波配置与请求不一致')
                pose = load_pose(path)
                result = observation_from_pose(pose, frame, self.settings,
                                               report['hmr_ms'], epoch, source='instanthmr')
                if self.filter_enabled:
                    # Reproject filtered camera-space points onto the inference image.
                    points = result.points_camera_m
                    matrix = np.asarray(report['matrix'], dtype=float)
                    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                        raise ValueError('InstantHMR 实际相机内参无效')
                    uv = np.full((len(points), 2), np.nan)
                    visible = points[:, 2] > 1e-6
                    projected = points[visible] @ matrix.T
                    uv[visible] = projected[:, :2] / projected[:, 2:]
                    applied = [name for key, name in (('pose', '姿态'), ('translation', '平移')) if active[key]]
                    result.diagnostics['reject_reason'] += ' · One Euro ' + '＋'.join(applied)
                else:
                    uv = result.keypoints_xy[INDICES]
                # Both sources are expressed on the undistorted input pixel grid.
                rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                                        (uv[:, 1] - k[1, 2]) / k[1, 1], np.ones(len(uv))))
                result.keypoints_xy[INDICES] = cv2.projectPoints(
                    rays, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
                result.diagnostics['instanthmr'] = dict(
                    report, overlay_2d_source='reprojected' if self.filter_enabled else 'model',
                    request_mono_ns=sent, loaded_mono_ns=time.monotonic_ns())
            except (KeyError, ValueError, OSError) as exc:
                with self._condition:
                    if stream_id != self.stream_id or epoch != self.vision_epoch:
                        continue
                    self._result = None
                self.frame_unavailable.emit((epoch, stream_id, frame.captured_mono_ns, str(exc)))
                continue
            with self._condition:
                if stream_id == self.stream_id:
                    self.publish_result(result, epoch)
