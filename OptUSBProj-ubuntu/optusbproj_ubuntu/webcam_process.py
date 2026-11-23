"""V4L2 calibrated RGB -> owned mmap; continuous reads while awaiting ACK.

Intrinsics validation is delegated to Studio, without loading any body model.
No JPEG IPC, mirroring, crop, depth, or inferred camera intrinsics.
"""
from __future__ import annotations
import argparse
from collections import deque
from importlib import import_module
from pathlib import Path
import select
import signal
import sys
import time

import cv2
import numpy as np

if __package__:
    from .orbbec_process import send, PhaseRateLimiter
    from .sam3d_studio_layout import studio_module_name
else:
    from orbbec_process import send, PhaseRateLimiter
    from sam3d_studio_layout import studio_module_name


def run(args):
    studio = Path(args.studio).resolve()
    sys.path.insert(0, str(studio))
    from studio_paths import path
    module = studio_module_name(studio, 'studio.cameras.webcam_camera_worker')
    calibration_path = path('webcam_calibration')
    original, k, d, digest = import_module(module).load_calibration(calibration_path)
    intrinsic = original['color_intrinsic']
    width, height = intrinsic['width'], intrinsic['height']
    cap = cv2.VideoCapture(original['device'], cv2.CAP_V4L2)
    mapping = None
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    try:
        if not cap.isOpened():
            raise RuntimeError('无法打开前置摄像头；请关闭 Studio 或其他占用程序')
        for prop, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                            (cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                            # V4L2 needs one buffer filling while we dequeue the
                            # other. One buffer halves FPS on this UVC camera.
                            (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 2),
                            (cv2.CAP_PROP_AUTOFOCUS, 0)):
            cap.set(prop, value)
        maps = cv2.initUndistortRectifyMap(k, d, None, k, (width, height), cv2.CV_16SC2)
        metadata = dict(camera_source='calibrated_webcam', device='已标定前置摄像头',
            device_path=original['device'], color_intrinsic=intrinsic,
            color_distortion=dict(model='BROWN_CONRADY', **dict.fromkeys(
                ('k1','k2','p1','p2','k3','k4','k5','k6'), 0.)),
            raw_color_distortion=original['color_distortion'], rgb_rectified=True,
            mirrored=False, capture_mode='rgb', alignment='none', frame_sync=False,
            calibration_sha256=digest, calibration_file=str(calibration_path),
            calibration_validation=original.get('validation', {}),
            profiles={'color':dict(width=width, height=height, fps=cap.get(cv2.CAP_PROP_FPS), format='RGB')},
            output_fps_limit=args.fps, warmup_seconds=args.warmup,
            timestamp_semantics='host_after_v4l2_read; NOT exposure time; no device clock')
        started = time.monotonic()
        limiter = PhaseRateLimiter(args.fps, started + args.warmup)
        available = True
        count = sent = skipped = 0
        capture_times, output_times = deque(), deque()
        def measured_fps(times, now):
            times.append(now)
            while len(times) > 2 and now - times[0] > 2_000_000_000:
                times.popleft()
            return (len(times)-1)*1e9/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None
        while not stopped:
            read_started = time.monotonic_ns()
            ok, raw = cap.read()
            received = time.monotonic_ns()
            if not ok:
                raise RuntimeError('前置摄像头读取失败')
            if raw.shape[:2] != (height, width):
                raise ValueError('实际分辨率与标定不一致；拒绝套用内参')
            # ACK normally arrives during the blocking USB read. Check after
            # read, otherwise we unnecessarily drop that newly captured frame.
            if select.select([sys.stdin], [], [], 0)[0]:
                response = sys.stdin.readline().strip()
                if response != 'ACK':
                    break
                available = True
            count += 1
            capture_fps = measured_fps(capture_times, received)
            if not available:
                skipped += 1
                continue
            if received / 1e9 < started + args.warmup or not limiter.accept(received / 1e9):
                continue
            rgb = cv2.cvtColor(cv2.remap(raw, *maps, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            decoded = time.monotonic_ns()
            if mapping is None:
                with Path(args.buffer).open('wb') as f:
                    f.truncate(rgb.nbytes)
                mapping = np.memmap(args.buffer, mode='r+', dtype=np.uint8, shape=rgb.shape)
                send(dict(type='ready', calibration=metadata, nbytes=rgb.nbytes,
                          layouts=[dict(shape=list(rgb.shape), dtype=rgb.dtype.str, offset=0)]))
            mapping[:] = rgb
            written = time.monotonic_ns()
            sent += 1
            output_fps = measured_fps(output_times, written)
            send(dict(type='frame', timing=dict(host_received_mono_ns=received,
                capture_read_started_mono_ns=read_started, capture_read_ms=(received-read_started)/1e6,
                measured_capture_fps=capture_fps, measured_output_fps=output_fps,
                color_decoded_mono_ns=decoded, capture_slot_written_mono_ns=written,
                capture_send_started_mono_ns=time.monotonic_ns(), color_index=count,
                capture_count=count, output_count=sent, bridge_busy_skipped=skipped)))
            available = False
        send(dict(type='stopped', capture_count=count, output_count=sent, bridge_busy_skipped=skipped))
    finally:
        cap.release()
        if mapping is not None:
            mapping._mmap.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--studio', required=True)
    parser.add_argument('--buffer', required=True)
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--warmup', type=float, default=2.)
    args = parser.parse_args()
    try:
        if not 0 < args.fps <= 30 or not 0 <= args.warmup <= 60:
            raise ValueError('帧率须为 (0,30]，预热须为 [0,60] 秒')
        run(args)
        return 0
    except Exception as exc:
        send(dict(type='error', message=f'前置摄像头采集失败：{exc}'))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
