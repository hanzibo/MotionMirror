#!/usr/bin/env python3
"""Offline real SAM + independent cuRobo process GPU contention benchmark.

No devices or outputs. RGB replay simulates a latest-frame camera; its timestamps
are NOT original hardware capture latency. Warmups are outside measured phases.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent), str(Path(__file__).resolve().parent)]
import numpy as np
from compare_curobo import (frozen_targets, targets_from_world, rest_transforms,
                            models_and_axes, reference, transforms, RotationOneEuro)
from optusbproj_ubuntu.curobo_experiment import CuroboOfflineIK, export_robot, SIDES
from optusbproj_ubuntu.sam3d_transport import ImageSlot, Undistorter
from optusbproj_ubuntu.rgbd_pose import camera_matrix, distortion_coefficients
from optusbproj_ubuntu.sam3d_runtime_info import implementation_fingerprint
from optusbproj_ubuntu.sam3d_studio_layout import load_launch_config


def distribution(values):
    v = np.asarray(values, dtype=float)
    return dict(zip(('median', 'p95', 'p99', 'max'), np.percentile(v, [50, 95, 99, 100]).tolist()))


def virtual_frame(now_ns, origin_ns, count, fps=30):
    """Newest virtual capture, with a past timestamp even across replay loops."""
    tick = max(0, (now_ns-origin_ns)*fps//1_000_000_000)
    return int(tick % count), origin_ns+int(tick*1_000_000_000//fps)


def event_pending(snapshot, consumed):
    """A phase/job pair is consumed once; newer input may overwrite a busy slot."""
    return snapshot["job"] >= 0 and (snapshot["generation"], snapshot["job"]) != consumed


def freshness_metrics(records, begin_ns):
    # Count every IK result, including held visual targets, not only first uses.
    valid = [r for r in records if r['job'] >= 0 and r['sam_done_ns'] >= begin_ns]
    if not valid:
        return {}
    ages = [(r['end_ns']-r['captured_ns'])/1e6 for r in valid]
    return dict(source_age_at_every_ik_ms=distribution(ages),
                results_older_than_250ms=sum(a > 250 for a in ages),
                results_older_than_500ms=sum(a > 500 for a in ages),
                freshness_samples=len(ages))


class Events:
    def __init__(self, proc, log, prefix='', sink=None):
        self.proc, self.queue, self.last = proc, queue.Queue(), deque(maxlen=8)
        def read():
            with Path(log).open('w') as f:
                for line in proc.stdout:
                    f.write(line)
                    self.last.append(line.rstrip())
                    if not line.startswith(prefix):
                        continue
                    try:
                        item = json.loads(line[len(prefix):])
                    except ValueError:
                        continue
                    if sink is not None:
                        sink(item)
                    self.queue.put(item)
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def wait(self, kind, timeout=60, **match):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            try:
                event = self.queue.get(timeout=.2)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError('Worker exited: '+'\n'.join(self.last))
                continue
            if event.get('type') in ('error', 'fatal'):
                raise RuntimeError(str(event))
            if event.get('type') == 'stage':
                print(event.get('message'), flush=True)
            if event.get('type') == kind and all(event.get(k) == v for k, v in match.items()):
                return event
        raise TimeoutError(f'Waiting for {kind}: '+ '\n'.join(self.last))


def send(proc, command):
    proc.stdin.write(json.dumps(command)+'\n')
    proc.stdin.flush()


def stop(proc):
    if proc is not None and proc.poll() is None:
        try:
            send(proc, dict(type='stop'))
            proc.wait(timeout=10)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def ik_worker(args):
    # Only this subprocess imports/initializes Torch CUDA for IK.
    models, _, tasks, _ = frozen_targets(args.cache)
    solver = CuroboOfflineIK(export_robot(args.output/'model', models))
    previous = np.concatenate([models[s].neutral for s in SIDES])
    for _ in range(5):
        previous, _ = solver.solve(tasks[0], previous)
    lock = threading.Condition()
    shared = dict(mode='idle', rate=0., trigger='periodic', generation=0, target=tasks[0], job=-1,
                  captured_ns=0, sam_done_ns=0, dispatched_ns=0, stop=False)
    def read():
        for line in sys.stdin:
            command = json.loads(line)
            with lock:
                if command['type'] == 'stop':
                    shared['stop'] = True
                elif command['type'] == 'phase':
                    shared.update(mode=command['name'], rate=command['rate'],
                                  generation=shared['generation']+1, trigger=command.get('trigger', 'periodic'))
                    if shared['trigger'] == 'event':
                        shared['job'] = -1
                elif command['type'] == 'target':
                    shared.update({k: v for k, v in command.items() if k != 'type'})
                lock.notify_all()
        with lock:
            shared['stop'] = True
            lock.notify_all()
    threading.Thread(target=read, daemon=True).start()
    def emit(**data):
        print('@@IK '+json.dumps(data), flush=True)
    emit(type='ready', torch=solver.torch.__version__, gpu=solver.torch.cuda.get_device_name())
    generation, due, consumed = -1, time.monotonic(), None
    while True:
        with lock:
            if shared['stop']:
                return
            snapshot = shared.copy()
            if generation != snapshot['generation']:
                generation, due = snapshot['generation'], time.monotonic()
                emit(type='phase', name=snapshot['mode'])
            if snapshot['trigger'] == 'event':
                if not event_pending(snapshot, consumed):
                    lock.wait(timeout=.1)
                    continue
            elif not snapshot['rate']:
                lock.wait(timeout=.1)
                continue
            wait = due-time.monotonic() if snapshot['trigger'] == 'periodic' else 0
            if wait > 0:
                lock.wait(timeout=wait)
                continue
            consumed = (snapshot['generation'], snapshot['job'])
        started = time.monotonic_ns()
        target = {k: np.asarray(v) for k, v in snapshot['target'].items()}
        previous, success = solver.solve(target, previous)
        ended = time.monotonic_ns()
        emit(type='ik', mode=snapshot['mode'], job=snapshot['job'], start_ns=started, end_ns=ended,
             solve_ms=(ended-started)/1e6, success=success, q=previous.tolist(),
             captured_ns=snapshot['captured_ns'], sam_done_ns=snapshot['sam_done_ns'],
             dispatched_ns=snapshot['dispatched_ns'], schedule_late_ms=max(0., (started/1e9-due)*1000) if snapshot['trigger'] == 'periodic' else 0.)
        due = max(due+1/snapshot['rate'], time.monotonic()) if snapshot['rate'] else time.monotonic()  # no backlog/catch-up burst


def run(args):
    import cv2
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Output must be empty')
    rows = [json.loads(line) for line in (args.sequence/'frames.jsonl').read_text().splitlines()]
    calibration = json.loads((args.sequence/'camera.json').read_text())['raw_calibration']
    intrinsic = calibration['color_intrinsics']
    undistorter = Undistorter()
    k, distortion = camera_matrix(intrinsic), distortion_coefficients(calibration['color_distortion'])
    sys.path.insert(0, str(args.studio.resolve()))
    LaunchConfig = load_launch_config(args.studio)
    config = LaunchConfig.from_dict(json.loads(args.config.read_text())) if args.config else LaunchConfig()
    config.validate()
    models, axes = models_and_axes()
    rest = rest_transforms()
    report = dict(status='running', source=str(args.sequence), duration_s=args.duration,
        config=config.to_dict(), implementation_before=implementation_fingerprint(args.studio),
        scope='Offline latest-frame 30fps RGB replay, real SAM and independent IK process; no hardware capture/output',
        phases={}, notes=['IK always warm-started, one seed, 80 iterations; 50Hz repeats latest visual target, no real IMU'])
    report_path = args.output/'report.json'
    ik_events, sam_events, gpu_samples = [], [], []
    halt = threading.Event()
    def monitor():
        with (args.output/'gpu.jsonl').open('w') as f:
            while not halt.is_set():
                try:
                    line = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu',
                                                    '--format=csv,noheader,nounits'], text=True, timeout=3).strip()
                    sample = dict(mono_ns=time.monotonic_ns(), values=[float(v.strip()) for v in line.split(',')])
                    gpu_samples.append(sample)
                    f.write(json.dumps(sample)+'\n'); f.flush()
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                halt.wait(.5)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    sam, ik = None, None
    try:
        def launch_ik(label):
            child = subprocess.Popen([sys.executable, '-u', __file__, str(args.sequence), str(args.cache),
                str(args.output), '--ik-worker'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
            events = Events(child, args.output/(label+'.log'), '@@IK ', ik_events.append)
            report[label+'_ready'] = events.wait('ready', 300)
            return child, events

        def set_ik(name, rate, trigger='periodic'):
            send(ik, dict(type='phase', name=name, rate=rate, trigger=trigger))
            ik_reader.wait('phase', name=name)

        def finish_phase(name, begin, end):
            sam_rows = [r for r in sam_events if r['mode'] == name]
            ik_rows = [r for r in ik_events if r.get('type') == 'ik' and r['mode'] == name]
            result = dict(start_ns=begin, end_ns=end, wall_s=(end-begin)/1e9,
                          sam_frames=len(sam_rows), ik_solves=len(ik_rows))
            if sam_rows:
                result['sam_fps'] = len(sam_rows)/result['wall_s']
                for metric in ('inference_ms', 'roundtrip_ms', 'observation_age_ms', 'mapping_ms'):
                    result[metric] = distribution([r[metric] for r in sam_rows])
            if ik_rows:
                result['ik_hz'] = len(ik_rows)/result['wall_s']
                result['ik_solve_ms'] = distribution([r['solve_ms'] for r in ik_rows])
                result['schedule_late_ms'] = distribution([r['schedule_late_ms'] for r in ik_rows])
                result['ik_success_fraction'] = sum(r['success'] for r in ik_rows)/len(ik_rows)
                result.update(freshness_metrics(ik_rows, begin))
                first = {}
                for row in ik_rows:
                    if row['job'] >= 0 and row['sam_done_ns'] >= begin:
                        first.setdefault(row['job'], row)
                if first:
                    result['visual_frames_consumed'] = len(first)
                    valid = [r for r in ik_rows if r['sam_done_ns'] >= begin and r['job'] >= 0]
                    result['duplicate_visual_solves'] = len(valid)-len(first)
                    result['visual_frames_not_consumed'] = len(sam_rows)-len(first)
                    if len(valid) > 1:
                        steps = np.rad2deg(np.abs(np.diff([r['q'] for r in valid], axis=0)))
                        result['joint_step_deg'] = distribution(steps.max(axis=1))
                    result['sam_result_to_first_ik_ms'] = distribution(
                        [(r['end_ns']-r['sam_done_ns'])/1e6 for r in first.values()])
                    result['virtual_capture_to_first_ik_ms'] = distribution(
                        [(r['end_ns']-r['captured_ns'])/1e6 for r in first.values()])
                    result['ik_start_wait_ms'] = distribution(
                        [(r['start_ns']-r['dispatched_ns'])/1e6 for r in first.values()])
            samples = [s['values'] for s in gpu_samples if begin <= s['mono_ns'] <= end]
            if samples:
                result['gpu'] = dict(zip(('memory_mib', 'utilization_pct', 'power_w', 'temperature_c'),
                                         [distribution(v) for v in np.asarray(samples).T]))
            report['phases'][name] = result
            report_path.write_text(json.dumps(report, indent=2))
            print(name, json.dumps(result), flush=True)

        if not args.event_comparison:
            ik, ik_reader = launch_ik('ik_alone_worker')
            begin = time.monotonic_ns()
            set_ik('ik_alone_50hz', 50)
            halt.wait(args.duration)
            set_ik('pause', 0)
            finish_phase('ik_alone_50hz', begin, time.monotonic_ns())
            stop(ik); ik = None
        with tempfile.TemporaryDirectory(prefix='wt901-gpu-share-', dir='/dev/shm') as folder:
            temp = Path(folder)
            (temp/'config.json').write_text(json.dumps(config.to_dict()))
            slot = ImageSlot(temp/'image.bgr')
            session = uuid.uuid4().hex
            env = dict(os.environ, BODYSTUDIO_CONFIG=str(temp/'config.json'), BODYSTUDIO_SESSION=session,
                       WT901_SAM_IMAGE_SLOT=str(slot.path))
            bridge = PROJECT/'optusbproj_ubuntu/sam3d_bridge_entry.py'
            sam = subprocess.Popen([sys.executable, '-u', str(bridge), '--bootstrap', str(args.studio), config.backend],
                cwd=args.studio, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
            reader = Events(sam, args.output/'sam-worker.log', '@@SAM3D ')
            report['sam_ready'] = reader.wait('ready', 600)
            if report['sam_ready']['actual_config'] != config.to_dict():
                raise ValueError('Requested/actual SAM config mismatch')
            job = 0
            def predict(frame, captured_ns):
                nonlocal job
                began = time.monotonic_ns()
                image = cv2.imread(str(args.sequence/rows[frame]['rgb']))
                if image is None:
                    raise ValueError('Unreadable RGB')
                image = undistorter.apply(image, k, distortion)
                command = dict(type='stream', config_id=config.config_id, session_id=session,
                    job=str(job), frame_index=job, output=str(temp), inference_type=config.mode,
                    stream_id=session, host_received_monotonic=captured_ns/1e9,
                    runtime_status=job % 100 == 0, camera_intrinsics=intrinsic, image_slot=slot.write(image))
                sent = time.monotonic_ns()
                send(sam, command)
                result = reader.wait('stream_mesh', job=str(job), timeout=60)
                received = time.monotonic_ns()
                with np.load(temp/'mesh.npz', allow_pickle=False) as pose:
                    estimate = SimpleNamespace(captured_mono_ns=captured_ns, diagnostics={
                        'raw_mhr70': pose['pred_keypoints_3d'], 'raw_mhr127_rotations': pose['pred_global_rots']})
                metrics = dict(job=job, frame=frame, captured_ns=captured_ns, sam_done_ns=received,
                    inference_ms=result['inference_seconds']*1000,
                    roundtrip_ms=(received-sent)/1e6, observation_age_ms=(received-captured_ns)/1e6,
                    prepare_ms=(sent-began)/1e6)
                job += 1
                return estimate, metrics
            estimate, _ = predict(0, time.monotonic_ns())
            ref = reference(estimate)
            def sam_phase(name, rate, duration=None, trigger='periodic', coordinated=False):
                if ik is not None:
                    set_ik(name, rate, trigger)
                filtering = RotationOneEuro()
                begin = time.monotonic_ns()
                end = begin+int((duration or args.duration)*1e9)
                while time.monotonic_ns() < end:
                    # Virtual 30fps capture: choose the newest available frame, never queue old inputs.
                    frame, captured_ns = virtual_frame(time.monotonic_ns(), begin, len(rows))
                    estimate, metrics = predict(frame, captured_ns)
                    mapped = time.monotonic_ns()
                    targets = targets_from_world(models, axes, rest, transforms(estimate, ref, filtering))
                    metrics.update(mode=name, mapping_ms=(time.monotonic_ns()-mapped)/1e6)
                    sam_events.append(metrics)
                    if ik is not None:
                        send(ik, dict(type='target', target={k: v.tolist() for k, v in targets.items()},
                            job=metrics['job'], captured_ns=captured_ns, sam_done_ns=metrics['sam_done_ns'],
                            dispatched_ns=time.monotonic_ns()))
                        if coordinated:
                            ik_reader.wait('ik', job=metrics['job'])
                # Drain the final visual frame before stopping the consumer.
                if ik is not None and trigger == 'event':
                    if not coordinated:
                        ik_reader.wait('ik', job=metrics['job'])
                elif ik is not None and rate:
                    time.sleep(1/rate+.02)
                ended = time.monotonic_ns()
                if ik is not None:
                    set_ik('pause', 0)
                finish_phase(name, begin, ended)
            if args.event_comparison:
                ik, ik_reader = launch_ik('shared_ik_worker')
                sam_phase('periodic_50hz_before', 50)
                sam_phase('event_latest', 0, trigger='event')
                sam_phase('event_coordinated', 0, trigger='event', coordinated=True)
                sam_phase('event_latest_repeat', 0, trigger='event')
                sam_phase('periodic_50hz_after', 50)
            else:
                sam_phase('sam_alone', 0)
                ik, ik_reader = launch_ik('shared_ik_worker')
                begin = time.monotonic_ns()
                set_ik('ik_50hz_sam_resident_idle', 50)
                halt.wait(args.duration)
                set_ik('pause', 0)
                finish_phase('ik_50hz_sam_resident_idle', begin, time.monotonic_ns())
                sam_phase('sam_ik_resident_idle_before', 0)
                sam_phase('shared_20hz', 20)
                sam_phase('shared_50hz', 50)
                sam_phase('shared_50hz_repeat', 50)
                sam_phase('sam_ik_resident_idle_after', 0)
            slot.close()
        report['implementation_after'] = implementation_fingerprint(args.studio)
        if report['implementation_after']['id'] != report['implementation_before']['id']:
            raise ValueError('SAM implementation changed during benchmark')
        report['status'] = 'complete'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        stop(ik); stop(sam)
        halt.set(); monitor_thread.join(timeout=5)
        report_path.write_text(json.dumps(report, indent=2))
        with (args.output/'sam-frames.jsonl').open('w') as f:
            for row in sam_events:
                f.write(json.dumps(row)+'\n')
        with (args.output/'ik-results.jsonl').open('w') as f:
            for row in ik_events:
                f.write(json.dumps(row)+'\n')
    print(report_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--studio', type=Path, default=Path('/home/hzb/Work/sam3d-body-deploy'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--duration', type=float, default=20)
    parser.add_argument('--event-comparison', action='store_true',
                        help='Paired periodic/event/coordinated/event/periodic phases')
    parser.add_argument('--ik-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error('duration must be positive')
    if args.ik_worker:
        ik_worker(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
