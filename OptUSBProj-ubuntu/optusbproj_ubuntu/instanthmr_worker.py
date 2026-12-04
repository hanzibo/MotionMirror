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


def validate_single_person(report):
    """Validate InstantHMR single-person contract when upstream reports candidate counts.

    Returns True when the frame explicitly passed strict single-person checks
    (detected_candidates == 1 and truncated is False), or False when talking to
    an older Studio that does not report candidate counts (safe for simulation
    preview, rejected for physical robot control). Raises ValueError when a
    multi-person or zero-person frame is detected.
    """
    if 'detected_candidates' not in report:
        return False
    candidates = report['detected_candidates']
    if candidates == 0:
        raise ValueError('InstantHMR 未检测到人体')
    if type(candidates) is not int or candidates != 1 or report.get('truncated') is not False:
        raise ValueError('InstantHMR 需要单人入镜')
    return True


class InstantHMRWorker(SAM3DWorker):
    def __init__(self, parent=None, *, settings, **kwargs):
        super().__init__(parent, settings=settings, **kwargs)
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
                selection = self.filter_selection()
                input_ns = self._input_submitted_ns
                if frame.captured_mono_ns < self.stream_started_ns:
                    continue
            prepared = time.monotonic_ns()
            if prepared - frame.captured_mono_ns > 500_000_000:
                continue
            index += 1
            job = str(index)
            intrinsic = frame.calibration['color_intrinsic']
            k = camera_matrix(intrinsic)
            distortion = distortion_coefficients(frame.calibration['color_distortion'])
            rgb = undistorter.apply(frame.frame_rgb, k, distortion)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode('.jpg', bgr)
            if not ok:
                raise ValueError('RGB 编码失败')
            path = folder / 'person_00.npz'
            path.unlink(missing_ok=True)
            request = dict(type='stream', job=job, output=str(folder), include_mhr127=True,
                           jpeg=base64.b64encode(jpeg).decode('ascii'), focal=float(k[0, 0]),
                           focal_source='calibrated_fx')
            sent = time.monotonic_ns()
            proc.stdin.write(json.dumps(request) + '\n')
            proc.stdin.flush()
            event = receive(30, job)
            if event is None:
                return
            received = time.monotonic_ns()
            try:
                if event['type'] != 'result':
                    raise ValueError(event.get('message', '未检测到人体'))
                report = event['report']
                if report.get('mhr127_format') != FORMAT:
                    raise ValueError('MHR127 输出格式不匹配')
                if (report['image_height'], report['image_width']) != rgb.shape[:2]:
                    raise ValueError('回传与输入图像尺寸不一致')
                single_person = validate_single_person(report)
                pose = load_pose(path)
                result = observation_from_pose(pose, frame, self.settings,
                                               report['hmr_ms'], epoch, source='instanthmr')
                self.filter_pose(result, pose, bgr, selection, (
                    stream_id, tuple(np.asarray(report['matrix']).flat)), report.get('bbox'))
                uv = result.keypoints_xy[INDICES]
                # Return model keypoints to the distorted capture grid.
                rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                                        (uv[:, 1] - k[1, 2]) / k[1, 1], np.ones(len(uv))))
                result.keypoints_xy[INDICES] = cv2.projectPoints(
                    rays, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
                loaded = time.monotonic_ns()
                result.diagnostics.update(
                    sam_single_person=single_person,
                    target_state='InstantHMR 单人观测' if single_person else 'InstantHMR 预览观测',
                    instanthmr=dict(
                        report, overlay_2d_source='model',
                        request_mono_ns=sent, loaded_mono_ns=loaded,
                    ),
                    sam_transport=dict(
                        job=job, session_id=stream_id,
                        inference_ms=float(report.get('hmr_ms', 0.0)),
                        worker_ms=float(report.get('worker_ms', 0.0)),
                        input_submitted_mono_ns=input_ns,
                        prepare_mono_ns=prepared,
                        encoded_mono_ns=sent,
                        submitted_mono_ns=sent,
                        result_mono_ns=received,
                        published_mono_ns=loaded,
                        input_skipped=self.input_skipped,
                        result_skipped=self.result_skipped,
                        capture_timing=frame.timing,
                        worker_timing=dict(
                            decode_ms=report.get('decode_ms'),
                            detector_ms=report.get('detector_ms'),
                            mhr127_ms=report.get('mhr127_ms'),
                            npz_write_ms=report.get('npz_write_ms'),
                        ),
                    ),
                )
            except (KeyError, ValueError, TypeError, OSError, ImportError, AttributeError, cv2.error) as exc:
                self.visual_gate.reset()
                with self._condition:
                    if stream_id != self.stream_id or epoch != self.vision_epoch:
                        continue
                    self._result = None
                self.frame_unavailable.emit((epoch, stream_id, frame.captured_mono_ns, str(exc)))
                continue
            with self._condition:
                if stream_id == self.stream_id:
                    self.publish_result(result, epoch)
            scene_sink = self.scene_mesh_sink
            if scene_sink is not None:
                try:
                    with np.load(path, allow_pickle=False) as data:
                        if 'pred_vertices' in data and 'faces' in data:
                            local_vertices = np.asarray(data['pred_vertices'], dtype=np.float32).copy()
                            translation = (np.asarray(data['pred_cam_t'], dtype=np.float32).reshape(3).copy()
                                           if 'pred_cam_t' in data else None)
                            faces = np.asarray(data['faces'], dtype=np.uint32).copy()
                            from .studio_mesh_stage import MeshFrame
                            scene_sink(MeshFrame(
                                vertices=local_vertices,
                                faces=faces,
                                model_kind='mhr',
                                source='instanthmr',
                                captured_mono_ns=frame.captured_mono_ns,
                                cam_t=translation,
                                vertices_in_camera_world=False,
                                **self._mesh_gate_metadata(frame.captured_mono_ns, pose, selection),
                            ))
                except Exception:
                    pass
