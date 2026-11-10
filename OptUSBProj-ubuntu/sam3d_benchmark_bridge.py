#!/usr/bin/env python3
"""Offline paired ABBA benchmark through the production raw SAM3DWorker.

No camera, robot, serial port or UDP receiver. Each variant uses an exclusive
Studio GPU lease. Timing excludes loading and real-input warmups. Reported age
starts at synthetic replay submission, and is NOT live capture-to-action latency.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PySide6 import QtCore

from optusbproj_ubuntu.fusion_capture import CameraObservation
from optusbproj_ubuntu.sam3d_dialog import DEFAULT
from optusbproj_ubuntu.sam3d_runtime_info import OPTIMIZATION_FLAGS
from optusbproj_ubuntu.sam3d_worker import SAM3DWorker


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def statistics(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)))


def verify_status(runtime, enabled):
    state = runtime.get('frame_status', {})
    assert runtime.get('sources_stable_during_load'), 'Sources changed during loading'
    assert state, 'Worker does not report real-frame optimization status'
    assert state['compile_actual'] == dict(decoder=True, mhr=True, interm=True)
    assert state['feedback_cache']['enabled'] == enabled
    assert state['keypoint_path']['enabled'] == enabled
    assert state['execution']['final_replay']['enabled'] == enabled
    assert state['execution']['body_io']['enabled'] == enabled
    if enabled:
        assert state['feedback_cache']['last'] == dict(computations=3, hits=2)
        assert state['keypoint_path']['eligible_config']
        assert state['keypoint_path']['graph_captured']
        assert state['execution']['final_replay']['graph_captured']


def verify_outputs(output, reports):
    files=reports[0]['runtime']['implementation']['files']
    assert all(r['runtime']['implementation']['files']==files for r in reports), 'Sources differ between variants'
    differences={}
    with np.load(output/'01-off/poses.npz') as baseline:
        assert not np.allclose(baseline['joints'][0],baseline['joints'][1]), 'Distinct inputs produced identical poses'
        for name in ('02-on','03-on','04-off'):
            differences[name]={}
            with np.load(output/name/'poses.npz') as actual:
                for key in baseline.files:
                    # Numerical parity only; no claim of ground-truth accuracy.
                    np.testing.assert_allclose(actual[key],baseline[key],rtol=1e-5,
                                               atol=1e-4 if key=='rotations' else 1e-5)
                    differences[name][key]=float(np.max(np.abs(actual[key]-baseline[key])))
    return differences


def run_variant(settings, frames, destination, enabled, runs, warmups, app):
    destination.mkdir()
    worker = SAM3DWorker(settings=settings, vision_epoch=destination.name)
    ready = threading.Event()
    errors = []
    invalid = []
    events = []
    worker.status.connect(lambda text: ready.set() if text.startswith('SAM 已预热就绪') else None,
                          QtCore.Qt.ConnectionType.DirectConnection)
    worker.error.connect(errors.append, QtCore.Qt.ConnectionType.DirectConnection)
    worker.status.connect(lambda text: invalid.append(text) if text.startswith('SAM 本帧无效') else None,
                          QtCore.Qt.ConnectionType.DirectConnection)
    worker.diagnostic_sink = events.append
    began = time.monotonic()
    worker.start()
    try:
        while not ready.wait(.02):
            app.processEvents()
            if errors: raise RuntimeError(errors[-1])
            if not worker.isRunning(): raise RuntimeError('Worker exited during startup')
            if time.monotonic()-began > 650: raise TimeoutError('Startup exceeded 650 s')
        load_seconds = time.monotonic()-began
        rows = []
        outputs = []
        for index in range(warmups+runs):
            image, calibration = frames[index % len(frames)]
            frame = CameraObservation(time.monotonic_ns(), 'orbbec', image, None, None,
                                      camera_calibration=calibration, camera_timing={})
            invalid.clear()
            worker.submit(frame)
            deadline = time.monotonic()+90
            while True:
                app.processEvents()
                if errors: raise RuntimeError(errors[-1])
                if invalid: raise RuntimeError(invalid[-1])
                result = worker.take_latest()
                if result is not None: break
                if not worker.isRunning(): raise RuntimeError('Worker exited before result')
                if time.monotonic()>deadline: raise TimeoutError('Frame exceeded 90 s')
                time.sleep(.001)
            assert result.captured_mono_ns == frame.captured_mono_ns
            assert result.diagnostics['vision_epoch'] == destination.name
            assert result.valid.all()
            rotations = np.asarray(result.diagnostics['raw_mhr127_rotations'])
            joints = np.asarray(result.diagnostics['raw_mhr127'])
            landmarks = np.asarray(result.diagnostics['raw_mhr70'])
            assert rotations.shape == (127,3,3) and joints.shape == (127,3)
            assert all(np.isfinite(x).all() for x in (rotations,joints,landmarks))
            if index == warmups-1: verify_status(worker.runtime_info, enabled)
            if index >= warmups:
                timing = result.diagnostics['sam_transport']
                rows.append(dict(frame_index=index, sample=index % len(frames),
                    inference_ms=result.inference_ms, worker_ms=timing['worker_ms'],
                    roundtrip_ms=(time.monotonic_ns()-frame.captured_mono_ns)/1e6,
                    prepare_ms=(timing['submitted_mono_ns']-timing['prepare_mono_ns'])/1e6))
                # Copies remain owned while subsequent requests reuse the image slot.
                if len(outputs)<len(frames): outputs.append((rotations.copy(),joints.copy(),landmarks.copy()))
        verify_status(worker.runtime_info, enabled)
        write_json(destination/'frames.json', rows)
        np.savez(destination/'poses.npz', rotations=np.stack([x[0] for x in outputs]),
                 joints=np.stack([x[1] for x in outputs]), landmarks=np.stack([x[2] for x in outputs]))
        report = dict(enabled=enabled, runs=runs, warmups=warmups, load_seconds=load_seconds,
                      runtime=worker.runtime_info,
                      timing={key:statistics([r[key] for r in rows]) for key in
                              ('inference_ms','worker_ms','roundtrip_ms','prepare_ms')})
        write_json(destination/'report.json',report)
        return report
    finally:
        worker.stop()
        if not worker.wait(10000): raise RuntimeError('Worker did not stop')
        write_json(destination/'events.json', events)
        if errors: write_json(destination/'errors.json',errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio', type=Path, required=True)
    parser.add_argument('--pose-set', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=60)
    parser.add_argument('--warmups', type=int, default=6)
    parser.add_argument('--samples', type=int, default=3)
    args = parser.parse_args()
    if args.runs<1 or args.warmups<1 or args.samples<2: parser.error('Invalid run/sample count')
    args.output.mkdir(parents=True, exist_ok=False)
    app = QtCore.QCoreApplication([])
    probe = subprocess.run([sys.executable, str(Path(__file__).parent/'optusbproj_ubuntu/sam3d_config_probe.py'),
                            str(args.studio.resolve()), json.dumps(DEFAULT)],
                           capture_output=True,text=True,check=True)
    settings=dict(json.loads(probe.stdout),studio=str(args.studio.resolve()))
    samples=json.loads((args.pose_set/'pose_set.json').read_text())['poses']
    frames=[]; sources=[]
    for row in [x for x in samples if x.get('sample')][:args.samples]:
        sample=args.pose_set/row['sample']
        path=sample/'rgb_raw.png'
        camera=json.loads((sample/'camera.json').read_text())
        image=cv2.imread(str(path))
        if image is None: raise ValueError(f'Cannot read {path}')
        raw=camera['raw_calibration']
        calibration=dict(color_intrinsic=raw['color_intrinsics'],
                         color_distortion=raw['color_distortion'],capture_mode='rgb')
        frames.append((cv2.cvtColor(image,cv2.COLOR_BGR2RGB),calibration))
        sources.append(dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            calibration=calibration))
    if len(frames)!=args.samples: raise ValueError('Not enough recorded samples')
    write_json(args.output/'inputs.json',dict(settings=settings, inputs=sources,
        scope='Offline raw-slot replay; no live camera/robot/display FPS. Synthetic capture clocks.',
        sequence=['off','on','on','off']))
    reports=[]
    for i,enabled in enumerate((False,True,True,False)):
        os.environ.update({key:'1' if enabled else '0' for key in OPTIMIZATION_FLAGS})
        os.environ.update(WT901_SAM_TRANSPORT='raw',BODYSTUDIO_GPU_KIND='exclusive')
        destination=args.output/(f'{i+1:02d}-'+('on' if enabled else 'off'))
        print(f'Variant {i+1}/4: {"on" if enabled else "off"}',flush=True)
        report=run_variant(settings,frames,destination,enabled,args.runs,args.warmups,app)
        reports.append(report)
        print(json.dumps(report['timing']),flush=True)
    parity=verify_outputs(args.output,reports)
    # Both variants have exactly the same warmup count and sample order.
    aggregate={}
    for label,ids in [('off',(0,3)),('on',(1,2))]:
        rows=[]
        for i in ids:
            name=f'{i+1:02d}-'+label
            rows.extend(json.loads((args.output/name/'frames.json').read_text()))
        aggregate[label]={key:statistics([r[key] for r in rows]) for key in reports[0]['timing']}
    write_json(args.output/'report.json',dict(passed=True, variants=reports, aggregate=aggregate,
        pose_max_abs_difference=parity,
        note='Pairwise numerical differences are not ground-truth accuracy. No live camera latency claim.'))


if __name__=='__main__': main()
