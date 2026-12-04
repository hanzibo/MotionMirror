"""WT901 bridge for the versioned FAB skeleton-only stream."""
from collections import deque
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np

from .rgbd_pose import INDICES, camera_matrix, distortion_coefficients
from .sam3d_observation import observation_from_pose
from .sam3d_transport import Undistorter
from .sam3d_worker import SAM3DWorker

STREAM = 'fab_mhr127_v1'
FORMAT = 'fab-mhr127-sam-native-v1'
FIELDS = {'pred_joint_coords': (127, 3), 'pred_global_rots': (127, 3, 3),
          'pred_keypoints_3d': (70, 3), 'pred_keypoints_2d': (70, 2), 'pred_cam_t': (3,)}


def check_ready(event):
    capabilities = event.get('capabilities', {})
    skeleton = capabilities.get(STREAM, {})
    if (capabilities.get('protocol_version') != 1
            or STREAM not in capabilities.get('stream_formats', [])
            or skeleton.get('supported') is not True or skeleton.get('format') != FORMAT
            or skeleton.get('skips_smpl_fit') is not True):
        raise ValueError(skeleton.get('reason') or 'Studio 未提供 FAB MHR127 v1；请检查 Studio 版本与执行后端')
    return skeleton


def read_pose(event, job, folder, rgb_shape, expected_matrix):
    if event.get('job') != job:
        raise ValueError('FAB 请求编号不匹配')
    if event.get('type') != 'result':
        raise ValueError(event.get('message', 'FAB 本帧预测失败'))
    candidates = event['detected_candidates']
    if candidates == 0:
        raise ValueError('FAB 未检测到人体')
    if type(candidates) is not int or candidates != 1 or event.get('truncated') is not False:
        raise ValueError('FAB 需要单人入镜')
    if event['people'] != 1 or event['stream_format'] != STREAM or event['mhr127_format'] != FORMAT:
        raise ValueError('FAB 骨骼结果格式不匹配')
    height, width = rgb_shape[:2]
    if (event['image_width'], event['image_height']) != (width, height):
        raise ValueError('FAB 回传图像尺寸不匹配')
    path = Path(event['skeleton_path']).resolve()
    if path.parent != folder or path.suffix != '.npz':
        raise ValueError('FAB 骨骼路径超出本次会话目录')
    matrix = np.asarray(event['matrix'], dtype=float)
    if matrix.shape != (3, 3) or not np.allclose(matrix, expected_matrix, rtol=1e-5, atol=1e-4):
        raise ValueError('FAB 实际相机内参与输入不匹配')
    with np.load(path, allow_pickle=False) as data:
        if (data['job'].shape != () or data['job'].item() != job
                or not np.array_equal(data['image_size'], [width, height])
                or data['matrix'].shape != (3, 3) or not np.allclose(data['matrix'], matrix)):
            raise ValueError('FAB 骨骼文件与本帧元数据不匹配')
        pose = {name: data[name] for name in FIELDS}
    for name, shape in FIELDS.items():
        array = pose[name]
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f'FAB 骨骼字段无效：{name}')
    rotations = pose['pred_global_rots']
    if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or np.any(np.linalg.det(rotations) < .99)):
        raise ValueError('FAB 全局旋转矩阵无效')
    return pose


def read_mesh(event, folder, faces_cache, pose, captured_mono_ns, *,
              visual_gates=None, bbox=None, keypoints_2d=None,
              pelvis_local=None, gated_pelvis_local=None):
    """Read on-demand FAB MHR/SMPL mesh frame with cached static topology."""
    mesh_raw = event.get('mesh_path')
    faces_raw = event.get('faces_path')
    mesh_kind = event.get('mesh_kind')
    if not mesh_raw or not faces_raw:
        return None
    if mesh_kind not in ('mhr', 'smpl'):
        raise ValueError(f'FAB 网格类型无效：{mesh_kind}')
    if event.get('mesh_includes_cam_t') is not False:
        raise ValueError('FAB 网格平移约定不匹配')
    coord = event.get('mesh_coordinate_frame')
    if coord is not None and coord != 'opencv_camera_local_m':
        raise ValueError(f'FAB 网格坐标系不受支持：{coord}')
    mesh_path = Path(mesh_raw).resolve()
    faces_path = Path(faces_raw).resolve()
    if mesh_path.parent != folder or mesh_path.suffix != '.npy':
        raise ValueError('FAB 网格顶点路径超出本次会话目录')
    if faces_path.parent != folder or faces_path.suffix != '.npy':
        raise ValueError('FAB 网格拓扑路径超出本次会话目录')
    vertices = np.ascontiguousarray(np.load(mesh_path, allow_pickle=False), dtype=np.float32)
    faces_key = str(faces_path)
    faces = faces_cache.get(faces_key)
    if faces is None:
        faces = np.ascontiguousarray(np.load(faces_path, allow_pickle=False), dtype=np.uint32)
        faces_cache[faces_key] = faces
    from .studio_mesh_stage import MeshFrame, validate_mesh_frame
    if pelvis_local is None:
        jc = pose.get('pred_joint_coords')
        if jc is not None and len(jc) > 1:
            p = np.asarray(jc[1], dtype=np.float32).reshape(3)
            if np.isfinite(p).all():
                pelvis_local = p.copy()
    frame = MeshFrame(
        vertices=vertices,
        faces=faces,
        model_kind=mesh_kind,
        source='fab',
        captured_mono_ns=int(captured_mono_ns),
        cam_t=np.asarray(pose['pred_cam_t'], dtype=np.float32).reshape(3).copy(),
        vertices_in_camera_world=False,
        visual_gates=visual_gates,
        bbox=bbox,
        keypoints_2d=keypoints_2d,
        pelvis_local=pelvis_local,
        gated_pelvis_local=gated_pelvis_local,
    )
    validate_mesh_frame(frame)
    return frame


class FabWorker(SAM3DWorker):
    def __init__(self, parent=None, *, settings, **kwargs):
        super().__init__(parent, settings=settings, **kwargs)
        self.stream_id = uuid.uuid4().hex

    def reset_input_stream(self):
        with self._condition:
            self.stream_id = uuid.uuid4().hex
            self._input = self._result = None

    def run(self):
        studio = Path(self.settings['studio'])
        config = self.settings['config']
        fit_flag = '--fit' if config.get('fit') else '--no-fit'
        command = [sys.executable, '-u', str(studio / 'studio_paths.py'), '--launch', 'fab',
                   '--model', config['model'], '--execution', config['execution'],
                   fit_flag, '--max-people', '1', '--warmup', str(config['warmup'])]
        events = queue.Queue()
        logs = deque(maxlen=12)
        proc = reader = None
        try:
            self.status.emit('FAB 正在加载并预热…')
            with self._condition:
                if not self._running:
                    return
                proc = self.process = subprocess.Popen(
                    command, cwd=studio, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                    bufsize=1, start_new_session=True)

            def read():
                for line in proc.stdout:
                    if line.startswith('@@FAB '):
                        try:
                            events.put(json.loads(line[6:]))
                            continue
                        except ValueError:
                            pass
                    logs.append(line.rstrip())

            reader = threading.Thread(target=read, daemon=True)
            reader.start()

            def receive(timeout, job=None):
                deadline = time.monotonic() + timeout
                while self._running and time.monotonic() < deadline:
                    try:
                        event = events.get(timeout=.1)
                    except queue.Empty:
                        if proc.poll() is not None:
                            raise RuntimeError('工作进程已退出\n' + '\n'.join(tuple(logs)))
                        continue
                    kind = event.get('type')
                    if kind == 'fatal':
                        raise RuntimeError(event.get('message', '工作进程启动失败'))
                    if kind == 'stage':
                        self.status.emit(event.get('message', 'FAB 加载中'))
                    if job is None and kind == 'ready':
                        return event
                    if job is not None and event.get('job') == job and kind in ('result', 'error'):
                        return event
                if self._running:
                    raise TimeoutError('等待 FAB 回报超时')
                return None

            ready = receive(600)
            if ready is None:
                return
            self.runtime_info = check_ready(ready)
            backend_raw = str(self.runtime_info.get('body_backend') or '')
            backend_label = f'TensorRT ({Path(backend_raw).name})' if backend_raw.endswith('.engine') else backend_raw
            self.status.emit(f"{config['model'].upper()} 已预热 · {backend_label} · 等待单人入镜")
            with tempfile.TemporaryDirectory(prefix='wt901-fab-',
                    dir='/dev/shm' if Path('/dev/shm').is_dir() else None) as folder:
                self._stream(proc, receive, Path(folder).resolve())
        except Exception as exc:
            if self._running:
                self.error.emit(f'FAB：{exc}')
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

    def _stream(self, proc, receive, folder):
        import cv2

        rgb_path = folder / 'image.rgb'
        output = folder / 'pose'
        undistort = Undistorter()
        faces_cache = {}
        supports_mesh = bool((self.runtime_info or {}).get('supports_mesh'))
        supported_kinds = tuple((self.runtime_info or {}).get('mesh_kinds') or ())
        preferred_kind = self.settings.get('config', {}).get('mesh_kind', 'mhr')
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
                epoch, stream_id = self.vision_epoch, self.stream_id
                selection = self.filter_selection()
                input_ns = self._input_submitted_ns
            prepared = time.monotonic_ns()
            if prepared - frame.captured_mono_ns > 500_000_000:
                continue
            index += 1
            job = str(index)
            try:
                k = camera_matrix(frame.calibration['color_intrinsic'])
                distortion = distortion_coefficients(frame.calibration['color_distortion'])
                rgb = undistort.apply(frame.frame_rgb, k, distortion)
                rgb.tofile(rgb_path)
                scene_sink = self.scene_mesh_sink
                request = dict(type='stream', job=job, stream_format=STREAM, output=str(output),
                               raw_rgb=str(rgb_path), shape=rgb.shape, matrix=k.tolist())
                if scene_sink is not None and supports_mesh and supported_kinds:
                    chosen_kind = preferred_kind if preferred_kind in supported_kinds else supported_kinds[0]
                    request['include_mesh'] = True
                    request['mesh_kind'] = chosen_kind
                sent = time.monotonic_ns()
                proc.stdin.write(json.dumps(request) + '\n')
                proc.stdin.flush()
                event = receive(30, job)
                if event is None:
                    return
                received = time.monotonic_ns()
                pose = read_pose(event, job, output, rgb.shape, k)
                elapsed = float(event['inference_ms'])
                if not np.isfinite(elapsed) or elapsed < 0:
                    raise ValueError('FAB 推理耗时无效')
                result = observation_from_pose(pose, frame, self.settings, elapsed, epoch, source='fab')
                if selection[0] == 'visual_gate':
                    self.filter_pose(result, pose, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                     selection, (stream_id, tuple(k.flat)), event['boxes'][0])
                else:
                    self.filter_pose(result, pose, None, selection, None)
                uv = result.keypoints_xy[INDICES]
                rays = np.column_stack(((uv[:, 0]-k[0, 2])/k[0, 0],
                                        (uv[:, 1]-k[1, 2])/k[1, 1], np.ones(len(uv))))
                result.keypoints_xy[INDICES] = cv2.projectPoints(
                    rays, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
                result.diagnostics.update(sam_single_person=True, target_state='FAB 单人观测',
                    fab_runtime=self.runtime_info,
                    sam_transport=dict(job=job, session_id=stream_id, inference_ms=elapsed,
                        input_submitted_mono_ns=input_ns, prepare_mono_ns=prepared,
                        encoded_mono_ns=sent, submitted_mono_ns=sent, result_mono_ns=received,
                        published_mono_ns=time.monotonic_ns(), input_skipped=self.input_skipped,
                        result_skipped=self.result_skipped, capture_timing=frame.timing,
                        worker_timing=dict(read_ms=event.get('read_ms'), save_ms=event.get('save_ms'))))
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
            if scene_sink is not None and event.get('mesh_path'):
                try:
                    mesh_frame = read_mesh(
                        event, output, faces_cache, pose, frame.captured_mono_ns,
                        **self._mesh_gate_metadata(frame.captured_mono_ns, pose, selection),
                    )
                    if mesh_frame is not None:
                        scene_sink(mesh_frame)
                except (KeyError, ValueError, TypeError, OSError):
                    pass
