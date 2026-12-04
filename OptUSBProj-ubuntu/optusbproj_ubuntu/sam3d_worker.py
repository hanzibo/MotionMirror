"""Headless Studio JSONL bridge: one in flight, latest input, bounded shutdown."""
from collections import deque
import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from PySide6 import QtCore
import numpy as np
from .rgbd_pose_worker import RGBDPoseWorker
from .sam3d_observation import observation_from_pose
from .sam3d_transport import ImageSlot, Undistorter, input_wait_breakdown
from .sam3d_runtime_info import implementation_fingerprint, optimization_snapshot, backbone_identity
from .sam3d_config_probe import normalize_settings
from .visual_pose_filter import VisualGate


class SAM3DWorker(RGBDPoseWorker):
    result_ready = QtCore.Signal()
    frame_unavailable = QtCore.Signal(object)
    def __init__(self, parent=None, *, settings, **kwargs):
        super().__init__(parent, **kwargs)
        self.settings = settings
        self.process = None
        self.mesh_sink = None
        self.scene_mesh_sink = None
        self.diagnostic_sink = None
        self.last_timing = {}
        self.runtime_info = {}
        self.filter_selection = lambda: ('one_euro', 0)
        self.visual_gate = VisualGate(settings.get('studio'))

    def filter_pose(self, result, pose, bgr, selection, geometry, box=None):
        result.diagnostics['visual_filter_selection'] = selection
        if selection[0] == 'visual_gate':
            self.visual_gate.apply(result, pose, bgr, (
                selection, result.diagnostics['vision_epoch'], geometry), box)

    def _mesh_gate_metadata(self, captured_mono_ns, pose, selection):
        meta = {}
        jc = pose.get('pred_joint_coords')
        if jc is not None and len(jc) > 1:
            pelvis = np.asarray(jc[1], dtype=np.float32).reshape(3)
            if np.isfinite(pelvis).all():
                meta['pelvis_local'] = pelvis.copy()
        if selection[0] != 'visual_gate':
            return meta
        if self.visual_gate.last_stamp != captured_mono_ns or self.visual_gate.last_gates is None:
            return meta
        meta['visual_gates'] = self.visual_gate.last_gates.copy()
        if self.visual_gate.last_box is not None:
            meta['bbox'] = self.visual_gate.last_box.copy()
        if self.visual_gate.last_pelvis is not None:
            meta['gated_pelvis_local'] = self.visual_gate.last_pelvis.copy()
        kp2d = pose.get('pred_keypoints_2d')
        if kp2d is not None:
            meta['keypoints_2d'] = np.asarray(kp2d, dtype=np.float32).copy()
        return meta

    def trace(self, stage, **values):
        if stage == 'prepare':self.last_timing = {}
        self.last_timing = dict(self.last_timing, stage=stage, stage_mono_ns=time.monotonic_ns(), **values)
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(dict(event='sam_'+stage, mono_s=time.monotonic(), **self.last_timing))

    def trace_runtime(self, stage):
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(dict(event='sam_'+stage, mono_s=time.monotonic(),
                                      sam_runtime=self.runtime_info))

    def stop(self):
        super().stop()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def publish_result(self, result, epoch):
        # Only the transition from empty to occupied schedules a GUI wakeup.
        with self._condition:
            if not self._running or epoch != self.vision_epoch:return False
            notify = self._result is None
            if self._result is not None:self.result_skipped += 1
            self._result = result
        if notify:self.result_ready.emit()
        return True

    def run(self):
        events = queue.Queue(maxsize=256)
        logs = deque(maxlen=20)
        session = uuid.uuid4().hex
        metadata = self.settings
        proc = None
        reader_thread = None
        config_file = None
        shared_folder = None
        slot = None
        try:
            # Studio may have added default fields since this profile was saved.
            # Recompute its signature before filtering events from the new worker.
            metadata=normalize_settings(metadata)
            env = os.environ.copy()
            config_file = tempfile.NamedTemporaryFile(mode='w',suffix='.json',delete=False)
            json.dump(metadata['config'],config_file);config_file.close()
            env.update(BODYSTUDIO_SESSION=session, BODYSTUDIO_CONFIG=config_file.name)
            fingerprint = implementation_fingerprint(metadata['studio'], env)
            # JPEG remains available for controlled A/B measurements and rollback.
            transport = os.environ.get('WT901_SAM_TRANSPORT', 'raw')
            if transport not in ('raw', 'jpeg'):raise ValueError('Unknown SAM transport')
            command_line = ['bash', metadata['launcher']]
            if transport == 'raw':
                shared_folder = tempfile.TemporaryDirectory(prefix='wt901-sam-image-',
                    dir='/dev/shm' if Path('/dev/shm').is_dir() else None)
                slot = ImageSlot(Path(shared_folder.name)/'image.bgr')
                env['WT901_SAM_IMAGE_SLOT'] = str(slot.path)
                command_line = [sys.executable, '-u', str(Path(__file__).with_name('sam3d_bridge_entry.py')),
                    '--bootstrap', metadata['studio'], metadata['config']['backend']]
            self.status.emit('SAM 加载并预热中；IMU 仍继续运行')
            proc = self.process = subprocess.Popen(command_line,
                cwd=metadata['studio'], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            def read():
                for line in proc.stdout:
                    logs.append(line.rstrip())
                    if line.startswith('@@SAM3D '):
                        try: events.put(json.loads(line[8:]), timeout=1)
                        except (ValueError,queue.Full): pass
            reader_thread = threading.Thread(target=read,daemon=True)
            reader_thread.start()
            def receive(kind, deadline, job=None):
                while self._running:
                    if proc.poll() is not None:
                        raise RuntimeError(f'SAM 进程退出：{proc.returncode}\n'+ '\n'.join(logs))
                    if time.monotonic()>deadline:
                        self.trace('timeout', job=job)
                        raise TimeoutError('SAM 等待超时')
                    try: event=events.get(timeout=.2)
                    except queue.Empty: continue
                    if event.get('session_id')!=session or event.get('config_id')!=metadata['signature']: continue
                    if event['type']=='stage': self.status.emit(event.get('message','SAM 加载中'))
                    if event['type']=='fatal': raise RuntimeError(str(event))
                    if event['type']=='error' and job is not None and event.get('job')==job:return event
                    if event['type']==kind and (job is None or event.get('job')==job): return event
                return None
            ready=receive('ready',time.monotonic()+600)
            if ready is None:return
            if ready.get('actual_config')!=metadata['config']:raise ValueError('SAM 实际配置不匹配')
            after_ready = implementation_fingerprint(metadata['studio'], env)
            self.runtime_info = dict(schema='wt901-sam-runtime-v1', run_id=session,
                config_id=metadata['signature'], actual_config=ready['actual_config'],
                implementation=fingerprint,
                sources_stable_during_load=fingerprint['id']==after_ready['id'],
                ready_status=optimization_snapshot(ready), frame_status={},
                backbone_engine=backbone_identity(optimization_snapshot(ready)),
                transport=transport)
            self.trace_runtime('ready')
            backbone=self.runtime_info['ready_status'].get('backbone',{})
            precision=backbone.get('precision',metadata['config'].get('backbone_precision','fp16').upper())
            self.status.emit(f'SAM 已预热就绪；骨干 {precision}；等待相机帧')
            import cv2
            undistorter = Undistorter()
            with tempfile.TemporaryDirectory(prefix='wt901-sam-') as folder:
                index=0
                previous_published_ns=None
                while self._running:
                    with self._condition:
                        while self._running and self._input is None:self._condition.wait(.2)
                        if not self._running:break
                        frame,self._input=self._input,None
                        input_submitted_ns=self._input_submitted_ns
                        epoch=self.vision_epoch
                        selection=self.filter_selection()
                    if time.monotonic_ns()-frame.captured_mono_ns>500_000_000:continue
                    index+=1;job=str(index)
                    prepare_ns=time.monotonic_ns()
                    self.trace('prepare', job=job, session_id=session,
                               input_skipped=self.input_skipped, result_skipped=self.result_skipped, captured_mono_ns=frame.captured_mono_ns,
                               prepare_mono_ns=prepare_ns, gui_submitted_mono_ns=input_submitted_ns,
                               input_submitted_mono_ns=input_submitted_ns,
                               capture_mode=frame.calibration.get('capture_mode', 'rgbd'),
                               capture_bridge_mono_ns=frame.timing.get('host_bridge_mono_ns'),
                               capture_timing={k:v for k,v in frame.timing.items()
                                               if k.endswith('_mono_ns') or k in ('capture_count','output_count')},
                               **input_wait_breakdown(input_submitted_ns,prepare_ns,previous_published_ns))
                    rgb=frame.frame_rgb
                    # Undistort RGB before monocular inference, preserving the original K.
                    calibration=frame.calibration
                    from .rgbd_pose import camera_matrix, distortion_coefficients
                    intrinsic=calibration['color_intrinsic']
                    k=camera_matrix(intrinsic)
                    rgb=undistorter.apply(rgb,k,distortion_coefficients(calibration['color_distortion']))
                    self.trace('undistorted', undistorted_mono_ns=time.monotonic_ns(), transport=transport)
                    bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                    command=dict(type='stream',config_id=metadata['signature'],session_id=session,job=job,frame_index=index,output=folder,
                        inference_type=metadata['config']['mode'],
                        runtime_status=index == 1 or index % 60 == 0,
                        host_received_monotonic=frame.captured_mono_ns/1e9,stream_id=session,
                        camera_intrinsics=intrinsic)
                    if slot is not None:
                        command['image_slot'] = slot.write(bgr)
                        payload_bytes = bgr.nbytes
                    else:
                        ok,jpeg=cv2.imencode('.jpg',bgr)
                        if not ok:raise ValueError('RGB 编码失败')
                        command['jpeg']=base64.b64encode(jpeg).decode()
                        payload_bytes = int(jpeg.size)
                    self.trace('encoded', encoded_mono_ns=time.monotonic_ns(),
                               image_bytes=payload_bytes, transport=transport)
                    proc.stdin.write(json.dumps(command)+'\n');proc.stdin.flush()
                    self.trace('submitted', submitted_mono_ns=time.monotonic_ns())
                    event=receive('stream_mesh',time.monotonic()+30,job)
                    if event is None:break
                    if event['type']=='error':
                        self.visual_gate.reset()
                        previous_published_ns=None
                        self.trace('invalid', message=event.get('message','预测失败'))
                        self.status.emit('SAM 本帧无效：'+event.get('message','预测失败')+'；冻结纠偏')
                        if event.get('backend_id') == 'fast' or selection[0] == 'visual_gate':
                            self.frame_unavailable.emit((epoch, frame.captured_mono_ns, event.get('message', '预测失败')))
                        continue
                    if 'runtime_status' in event:
                        self.runtime_info = dict(self.runtime_info,
                            frame_status=optimization_snapshot(event), status_frame_index=index)
                        self.trace_runtime('runtime')
                    self.trace('worker_result', result_mono_ns=time.monotonic_ns(),
                               inference_ms=event['inference_seconds']*1000,
                               worker_ms=event.get('worker_seconds',0)*1000,
                               worker_timing=event.get('wt901_timing',{}))
                    with np.load(Path(folder)/'mesh.npz',allow_pickle=False) as data:
                        pose={key:data[key].copy() for key in data.files if key!='faces' and key!='pred_vertices'}
                    self.trace('loaded', loaded_mono_ns=time.monotonic_ns())
                    result=observation_from_pose(pose,frame,metadata,event['inference_seconds']*1000,epoch)
                    try:
                        self.filter_pose(result, pose, bgr, selection, tuple(k.flat))
                    except (ValueError, TypeError, OSError, ImportError, AttributeError, cv2.error) as exc:
                        self.visual_gate.reset()
                        self.status.emit(f'视觉门控失败：{exc}')
                        self.frame_unavailable.emit((epoch, frame.captured_mono_ns, str(exc)))
                        continue
                    # Fast stream submits no ROI or mask and requires exactly one detection.
                    result.diagnostics['sam_single_person'] = event.get('backend_id') == 'fast'
                    result.diagnostics['sam_runtime'] = self.runtime_info
                    # Overlay/replay uses the original captured RGB, not the undistorted inference grid.
                    from .rgbd_pose import INDICES
                    uv=result.keypoints_xy[INDICES]
                    rays=np.column_stack(((uv[:,0]-k[0,2])/k[0,0],(uv[:,1]-k[1,2])/k[1,1],np.ones(8)))
                    result.keypoints_xy[INDICES]=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,distortion_coefficients(calibration['color_distortion']))[0].reshape(8,2)
                    published = time.monotonic_ns()
                    previous_published_ns = published
                    result.diagnostics['sam_transport'] = dict(self.last_timing,
                        result_built_mono_ns=published, published_mono_ns=published)
                    self.publish_result(result, epoch)
                    self.trace('published', completed_mono_ns=result.completed_mono_ns,
                               published_mono_ns=time.monotonic_ns())
                    sink = self.mesh_sink
                    scene_sink = self.scene_mesh_sink
                    if sink is not None or scene_sink is not None:
                        # Publish control observation first. Read mesh only on demand,
                        # and copy it before the next job overwrites mesh.npz.
                        began = time.monotonic()
                        try:
                            with np.load(Path(folder)/'mesh.npz',allow_pickle=False) as data:
                                local_vertices = np.asarray(data['pred_vertices'],dtype=np.float32).copy()
                                translation = np.asarray(data['pred_cam_t'],dtype=np.float32).reshape(3).copy()
                                faces = np.asarray(data['faces'],dtype=np.uint32).copy()
                            if sink is not None:
                                sink(dict(rgb=rgb,vertices=local_vertices + translation,faces=faces,k=k,
                                          captured_mono_ns=frame.captured_mono_ns))
                            if scene_sink is not None:
                                from .studio_mesh_stage import MeshFrame
                                scene_sink(MeshFrame(
                                    vertices=local_vertices,
                                    faces=faces,
                                    model_kind='mhr',
                                    source='sam3d',
                                    captured_mono_ns=frame.captured_mono_ns,
                                    cam_t=translation,
                                    vertices_in_camera_world=False,
                                    **self._mesh_gate_metadata(frame.captured_mono_ns, pose, selection),
                                ))
                            self.trace('mesh_submitted', mesh_prepare_ms=(time.monotonic()-began)*1000)
                        except Exception as exc:
                            self.trace('mesh_error', message=str(exc))
                            self.status.emit('网格数据无效，骨架推理继续：'+str(exc))
        except Exception as exc:
            if self._running:self.error.emit('SAM：'+str(exc))
        finally:
            if proc is not None:
                if proc.poll() is None:proc.terminate()
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                if reader_thread is not None:reader_thread.join(timeout=2)
                proc.stdin.close()
                proc.stdout.close()
            self.process=None
            if slot is not None:slot.close()
            if shared_folder is not None:shared_folder.cleanup()
            if config_file is not None:Path(config_file.name).unlink(missing_ok=True)
