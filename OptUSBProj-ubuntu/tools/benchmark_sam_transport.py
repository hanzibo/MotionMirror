"""CPU image-pipeline A/B benchmark with a real child process, no model/camera."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from optusbproj_ubuntu.sam3d_transport import ImageSlot, Undistorter, read_slot
from optusbproj_ubuntu.rgbd_pose import camera_matrix, distortion_coefficients


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path)
    parser.add_argument('--samples',type=int,default=100)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reader',type=Path)
    args=parser.parse_args()
    if args.reader:
        for line in sys.stdin:
            c=json.loads(line)
            if 'image_slot' in c:image=read_slot(args.reader,c['image_slot'])
            else:image=cv2.imdecode(np.frombuffer(base64.b64decode(c['jpeg']),np.uint8),cv2.IMREAD_COLOR)
            print(json.dumps(dict(shape=image.shape)),flush=True)
        return
    calibration=json.loads((args.session/'camera_calibration.json').read_text())
    k=camera_matrix(calibration['color_intrinsic'])
    d=distortion_coefficients(calibration['color_distortion'])
    files=sorted((args.session/'frames').glob('*.jpg'))
    if not files:raise ValueError('No recorded RGB frames')
    images=[cv2.cvtColor(cv2.imread(str(files[i])),cv2.COLOR_BGR2RGB)
            for i in np.linspace(0,len(files)-1,min(10,len(files)),dtype=int)]
    report=dict(session=str(args.session),shape=list(images[0].shape),samples=args.samples,
                note='CPU image preparation + actual pipe roundtrip/read; excludes model and camera waiting',modes={})
    with tempfile.TemporaryDirectory(dir='/dev/shm' if Path('/dev/shm').is_dir() else None) as folder:
        slot=ImageSlot(Path(folder)/'image.bgr')
        try:
            for mode in ('original_jpeg','cached_jpeg','cached_raw'):
                cache=Undistorter();elapsed=[];prepare=[]
                child=subprocess.Popen([sys.executable,__file__,'--reader',str(slot.path)],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
                try:
                    for index in range(args.samples+10):
                        image=images[index%len(images)]
                        began=time.perf_counter_ns()
                        rgb=cv2.undistort(image,k,d) if mode=='original_jpeg' else cache.apply(image,k,d)
                        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                        if mode=='cached_raw':command=dict(image_slot=slot.write(bgr))
                        else:
                            ok,jpeg=cv2.imencode('.jpg',bgr)
                            if not ok:raise ValueError('JPEG encode failed')
                            command=dict(jpeg=base64.b64encode(jpeg).decode())
                        encoded=time.perf_counter_ns()
                        child.stdin.write(json.dumps(command)+'\n');child.stdin.flush()
                        response=json.loads(child.stdout.readline())
                        assert response['shape']==list(image.shape)
                        ended=time.perf_counter_ns()
                        if index>=10:
                            elapsed.append((ended-began)/1e6);prepare.append((encoded-began)/1e6)
                finally:
                    child.stdin.close()
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    child.stdout.close()
                report['modes'][mode]={label:dict(zip(('median_ms','p95_ms'),np.percentile(values,[50,95]).tolist()))
                    for label,values in [('prepare',prepare),('prepare_and_roundtrip',elapsed)]}
        finally:slot.close()
    output=json.dumps(report,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(output+'\n')
    print(output)


if __name__=='__main__':main()
