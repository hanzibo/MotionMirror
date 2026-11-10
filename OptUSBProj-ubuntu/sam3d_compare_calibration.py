#!/usr/bin/env python3
"""Replay identical recorded RGB frames through Studio profiles, then refit.

Never opens a camera/serial port or writes to the original recording. Derived
sessions reference its immutable inputs. Completion times are offline simulated
availability, not measured original live latency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, Qt

from optusbproj_ubuntu.analysis_context import AnalysisContext
from optusbproj_ubuntu.rgbd_camera_analysis import analyze_camera
from optusbproj_ubuntu.sam3d_worker import SAM3DWorker


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def options(session, output):
    guide=read_json(session/'camera_guide.json')
    from optusbproj_ubuntu.camera_protocol import camera_phases
    phases,_=camera_phases(guide)
    holds={e['step']:e for e in guide['events'] if e['phase']=='hold'}
    return SimpleNamespace(session=session,output=output,parts=guide['participants'],
        live_state=True,static_train_only=True,max_offset_deg=guide.get('heading_max_offset_deg',30.),
        neutral=(holds['neutral']['start_s']+.5,holds['neutral']['end_s']-.2),
        train=(holds['neutral']['start_s'],max(holds[p]['end_s'] for p in phases)))


def profiles(config):
    base=dict(config,one_euro_enabled=False,smpl_enabled=False,smpl_smoothing=False)
    return {
        'fast384-body':dict(base,backend='fast',mode='body',image_size=384),
        'fast512-body':dict(base,backend='fast',mode='body',image_size=512),
        'fast512-full':dict(base,backend='fast',mode='full',image_size=512),
        'standard512-body':dict(base,backend='standard',mode='body',image_size=512,
            trt_backbone=False,trt_detector=False,decoder_compile=False,mhr_compile=False,interm_compile=False),
    }


def run_profile(source, destination, settings, source_rows, app):
    destination.mkdir()
    derived=destination/'session';derived.mkdir()
    epoch=uuid.uuid4().hex
    for name in ('imu.csv','runtime_pose.jsonl','camera.jsonl','camera_calibration.json','frames'):
        (derived/name).symlink_to(source/name, target_is_directory=name=='frames')
    for name in ('manifest.json','camera_guide.json'):
        data=read_json(source/name)
        data.update(vision_config=settings,vision_epoch=epoch,
                    offline_source_session=str(source),offline_inference=True)
        write_json(derived/name,data)
    write_json(destination/'requested_config.json',settings)
    calibration=read_json(source/'camera_calibration.json')
    worker=SAM3DWorker(settings=settings,vision_epoch=epoch)
    ready=threading.Event();errors=[];invalid=[]
    def status(message):
        if message.startswith('SAM 已预热就绪'):ready.set()
        if message.startswith('SAM 本帧无效'):invalid.append(message)
        print(destination.name,message,flush=True)
    worker.status.connect(status,Qt.ConnectionType.DirectConnection)
    worker.error.connect(errors.append,Qt.ConnectionType.DirectConnection)
    started=time.monotonic();worker.start();skips=[];times=[]
    try:
        while not ready.wait(.05):
            app.processEvents()
            if errors:raise RuntimeError(errors[-1])
            if time.monotonic()-started>650:raise TimeoutError('模型启动/预热超时')
        load_seconds=time.monotonic()-started
        with (derived/'vision.jsonl').open('w') as stream:
            for index,old in enumerate(source_rows):
                image=cv2.imread(str(source/old['frame']))
                if image is None:raise ValueError('无法读取录制帧：'+str(old['frame']))
                frame=SimpleNamespace(frame_rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB),
                    captured_mono_ns=time.monotonic_ns(),rgbd=SimpleNamespace(calibration=calibration))
                invalid.clear();worker.submit(frame);deadline=time.monotonic()+90
                while True:
                    app.processEvents()
                    if errors:raise RuntimeError(errors[-1])
                    result=worker.take_latest()
                    if result is not None:break
                    if invalid:break
                    if time.monotonic()>deadline:raise TimeoutError('录制帧推理超时：'+str(old['frame']))
                    time.sleep(.002)
                if result is None:
                    skips.append(dict(frame=old['frame'],reason=invalid[-1]));continue
                elapsed=time.monotonic_ns()-frame.captured_mono_ns
                result.captured_mono_ns=old['captured_mono_ns']
                result.completed_mono_ns=result.captured_mono_ns+elapsed
                row=result.to_record();row['frame']=old['frame']
                row['diagnostics']['offline_reinference']=True
                row['diagnostics']['availability_note']='source timestamp + offline per-frame elapsed; not original live latency'
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                times.append(result.inference_ms)
                if (index+1)%100==0:print(destination.name,f'{index+1}/{len(source_rows)}',flush=True)
    finally:
        worker.stop()
        if not worker.wait(10000):raise RuntimeError('工作进程尚未退出，停止后续方案')
    info=dict(load_and_warmup_seconds=load_seconds,source_frames=len(source_rows),
        successful_frames=len(times),skipped=skips,
        inference_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95))) if times else None,
        elapsed_seconds=time.monotonic()-started)
    write_json(destination/'run.json',info)
    return analyze_camera(options(derived,destination/'analysis'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--studio',type=Path,default=Path.home()/'Work/sam3d-body-deploy')
    parser.add_argument('--profiles',nargs='+',choices=('fast384-body','fast512-body','fast512-full','standard512-body'),
                        default=['fast384-body','fast512-body','fast512-full','standard512-body'])
    args=parser.parse_args();source=args.session.resolve();out=args.output.resolve()
    if out.exists() or out.is_relative_to(source):raise ValueError('输出需为录制之外的新目录')
    source_context=AnalysisContext(source)
    manifest=source_context.manifest;rows=source_context.vision
    if manifest.get('vision_config',{}).get('backend')!='sam3d':raise ValueError('需要已有 SAM 观测的录制，以固定同一组样本')
    files=('manifest.json','camera_guide.json','vision.jsonl','camera.jsonl','camera_calibration.json','runtime_pose.jsonl','imu.csv')
    hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in files}
    configs=profiles(manifest['vision_config']['config'])
    out.mkdir(parents=True)
    write_json(out/'provenance.json',dict(source_session=str(source),source_sha256=hashes,
        sample_policy='all original SAM frame IDs, same chronological order; saved JPEG re-encoded by live bridge',
        note='offline accuracy comparison, not live throughput or physical ground truth; no camera or robot control'))
    app=QCoreApplication.instance() or QCoreApplication([])
    baseline=analyze_camera(options(source,out/'original-corrected-policy'),context=source_context)
    summary={'original':baseline,'profiles':{}}
    for name in args.profiles:
        try:
            probe=Path(__file__).parent/'optusbproj_ubuntu/sam3d_config_probe.py'
            config=json.loads(subprocess.check_output([sys.executable,str(probe),str(args.studio),json.dumps(configs[name])],text=True))
            config['studio']=str(args.studio.resolve())
            summary['profiles'][name]=run_profile(source,out/name,config,rows,app)
        except Exception as exc:
            summary['profiles'][name]={'error':str(exc)}
            print(name,'FAILED',str(exc),flush=True)
        write_json(out/'summary.json',summary)
    source_context.check_session(source)
    after={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in files}
    if hashes!=after:raise RuntimeError('原始录制完整性校验失败')
    write_json(out/'source_integrity.json',dict(unchanged=True,sha256=after))
    print('Comparison saved:',out,flush=True)


if __name__=='__main__':main()
