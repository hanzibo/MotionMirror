#!/usr/bin/env python3
"""Offline Studio RGB-D sequence -> frozen SAM poses, using the live bridge.

No camera is opened. Depth is not read. One request is in flight at a time.
"""
import argparse
from collections import deque
import hashlib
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
import numpy as np
from optusbproj_ubuntu.sam3d_transport import ImageSlot, Undistorter
from optusbproj_ubuntu.rgbd_pose import camera_matrix, distortion_coefficients
from optusbproj_ubuntu.sam3d_runtime_info import implementation_fingerprint
from optusbproj_ubuntu.sam3d_studio_layout import load_launch_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--studio', type=Path, default=Path('/home/hzb/Work/sam3d-body-deploy'))
    parser.add_argument('--config', type=Path, help='Studio launch configuration JSON')
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.stride < 1 or args.limit < 0:
        parser.error('stride must be positive and limit nonnegative')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output must be empty; never silently mix prediction caches')
    sys.path.insert(0, str(args.studio.resolve()))
    LaunchConfig = load_launch_config(args.studio)
    config = (LaunchConfig.from_dict(json.loads(args.config.read_text()))
              if args.config else LaunchConfig())
    config.validate()
    rows = [json.loads(line) for line in (args.sequence/'frames.jsonl').read_text().splitlines()]
    rows = rows[::args.stride]
    if args.limit:
        rows = rows[:args.limit]
    calibration = json.loads((args.sequence/'camera.json').read_text())['raw_calibration']
    intrinsic = calibration['color_intrinsics']
    k = camera_matrix(intrinsic)
    distortion = distortion_coefficients(calibration['color_distortion'])
    session = uuid.uuid4().hex
    manifest = dict(schema=1, source=str(args.sequence.resolve()),
                    frames_sha256=hashlib.sha256((args.sequence/'frames.jsonl').read_bytes()).hexdigest(),
                    camera_sha256=hashlib.sha256((args.sequence/'camera.json').read_bytes()).hexdigest(),
                    config=config.to_dict(), config_id=config.config_id, stride=args.stride,
                    frames_requested=len(rows), status='running',
                    scope='Offline RGB only; no IMU, no ground truth, no robot output')
    manifest['implementation_before'] = implementation_fingerprint(args.studio)
    manifest_path = args.output/'manifest.json'
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    save_manifest()
    events, logs = queue.Queue(), deque(maxlen=30)
    import cv2
    proc = None
    with tempfile.TemporaryDirectory(prefix='wt901-sam-offline-', dir='/dev/shm') as temporary:
        temp = Path(temporary)
        (temp/'config.json').write_text(json.dumps(config.to_dict()))
        slot = ImageSlot(temp/'image.bgr')
        env = dict(os.environ, BODYSTUDIO_SESSION=session,
                   BODYSTUDIO_CONFIG=str(temp/'config.json'), WT901_SAM_IMAGE_SLOT=str(slot.path))
        bridge = Path(__file__).resolve().parents[1]/'optusbproj_ubuntu/sam3d_bridge_entry.py'
        try:
            proc = subprocess.Popen([sys.executable, '-u', str(bridge), '--bootstrap',
                str(args.studio.resolve()), config.backend], cwd=args.studio, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1)
            def read():
                with (args.output/'worker.log').open('w') as logfile:
                    for line in proc.stdout:
                        logfile.write(line)
                        logs.append(line.rstrip())
                        if line.startswith('@@SAM3D '):
                            try:
                                events.put(json.loads(line[8:]))
                            except ValueError:
                                pass
            thread = threading.Thread(target=read, daemon=True)
            thread.start()
            def receive(kind, timeout, job=None):
                end = time.monotonic()+timeout
                while time.monotonic() < end:
                    try:
                        event = events.get(timeout=.2)
                    except queue.Empty:
                        if proc.poll() is not None:
                            raise RuntimeError('Worker exited: '+'\n'.join(logs))
                        continue
                    if event.get('session_id') != session or event.get('config_id') != config.config_id:
                        continue
                    if event['type'] == 'stage':
                        print(event.get('message', ''), flush=True)
                    if event['type'] in ('fatal', 'error') and (job is None or event.get('job') == job):
                        raise RuntimeError(str(event))
                    if event['type'] == kind and (job is None or event.get('job') == job):
                        return event
                raise TimeoutError('Worker timeout: '+'\n'.join(logs))
            manifest['ready'] = receive('ready', 600)
            if manifest['ready'].get('actual_config') != config.to_dict():
                raise RuntimeError('Actual worker configuration differs from requested configuration')
            save_manifest()
            undistorter = Undistorter()
            with (args.output/'frames.jsonl').open('w') as index:
                for i, row in enumerate(rows):
                    image_path = args.sequence/row['rgb']
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError(f'Unreadable image: {image_path}')
                    image = undistorter.apply(image, k, distortion)
                    job = str(i)
                    command = dict(type='stream', config_id=config.config_id, session_id=session,
                        job=job, frame_index=i, output=str(temp), inference_type=config.mode,
                        runtime_status=i == 0, host_received_monotonic=row['host_monotonic_ns']/1e9,
                        stream_id=session, camera_intrinsics=intrinsic, image_slot=slot.write(image))
                    proc.stdin.write(json.dumps(command)+'\n')
                    proc.stdin.flush()
                    result = receive('stream_mesh', 60, job)
                    filename = f'{i:06d}.npz'
                    with np.load(temp/'mesh.npz', allow_pickle=False) as data:
                        values = {key: data[key] for key in
                                  ('pred_keypoints_3d', 'pred_joint_coords', 'pred_global_rots')}
                        if not all(np.isfinite(v).all() for v in values.values()):
                            raise ValueError('Nonfinite model prediction')
                        np.savez_compressed(args.output/filename, **values)
                    record = dict(frame=row['frame'], relative_time_s=row['relative_time_s'],
                        captured_mono_ns=row['host_monotonic_ns'], pose=filename,
                        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        inference_ms=result['inference_seconds']*1000)
                    if 'runtime_status' in result:
                        manifest['runtime_status'] = result['runtime_status']
                    index.write(json.dumps(record)+'\n')
                    index.flush()
                    if i % 20 == 0:
                        print(f'{i+1}/{len(rows)} frames; {record["inference_ms"]:.1f} ms', flush=True)
            manifest.update(status='complete', frames_exported=len(rows))
            manifest['implementation_after'] = implementation_fingerprint(args.studio)
            if manifest['implementation_before']['id'] != manifest['implementation_after']['id']:
                raise RuntimeError('Studio implementation changed during the export')
        except BaseException as exc:
            manifest.update(status='failed', error=str(exc))
            raise
        finally:
            save_manifest()
            slot.close()
            if proc is not None:
                if proc.poll() is None:
                    proc.stdin.write(json.dumps(dict(type='stop', session_id=session))+'\n')
                    proc.stdin.flush()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                thread.join(timeout=2)
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
