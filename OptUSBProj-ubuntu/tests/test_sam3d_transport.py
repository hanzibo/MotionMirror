"""CPU/child-process transport contracts; no camera, model or robot required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import time
import cv2
import numpy as np
from optusbproj_ubuntu.sam3d_transport import ImageSlot, Undistorter, read_slot, input_wait_breakdown
from optusbproj_ubuntu import sam3d_bridge_entry


class TransportTests(unittest.TestCase):
    def test_wait_split_distinguishes_previous_job_from_ready_delay(self):
        ms=1_000_000
        split=input_wait_breakdown(100*ms,125*ms,124*ms)
        self.assertEqual(split,dict(input_wait_ms=25,input_wait_previous_job_ms=24,input_wait_after_ready_ms=1))
        split=input_wait_breakdown(130*ms,131*ms,124*ms)
        self.assertEqual(split,dict(input_wait_ms=1,input_wait_previous_job_ms=0,input_wait_after_ready_ms=1))
        self.assertEqual(input_wait_breakdown(0,ms,None),dict(input_wait_ms=1))

    def test_lossless_owned_frames_and_resize(self):
        with tempfile.TemporaryDirectory() as folder:
            slot = ImageSlot(Path(folder)/'slot')
            try:
                first = np.random.default_rng(4).integers(0,256,(120,160,3),dtype=np.uint8)
                desc = slot.write(first)
                previous = read_slot(slot.path, desc)
                np.testing.assert_array_equal(first, previous)
                for shape in ((120,160,3),(80,120,3)):
                    frame = np.zeros(shape,np.uint8)
                    np.testing.assert_array_equal(frame,read_slot(slot.path,slot.write(frame)))
                np.testing.assert_array_equal(first, previous)
                with self.assertRaises(ValueError):read_slot(slot.path,desc)
            finally:slot.close()

    def test_cached_remap_matches_opencv_and_invalidates(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0,256,(240,320,3),dtype=np.uint8)
        k = np.array([[300.,0,160],[0,300,120],[0,0,1]])
        distortion = np.array([.1,-.02,.001,.002,0.])
        cache = Undistorter()
        for scale in (1.,1.,1.1):
            d = distortion * scale
            actual = cache.apply(image,k,d)
            expected = cv2.undistort(image,k,d)
            np.testing.assert_array_equal(actual,expected)

    def test_real_child_bootstrap_both_backends_and_jpeg_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'studio_paths.py').write_text(
                'import os,sys\nfrom pathlib import Path\n'
                'def path(key):return Path(sys.executable)\n'
                'def environment(kind):return dict(os.environ)\n')
            (root/'stream_protocol.py').write_text('def read_image(command):return "legacy"\n')
            script = ('import json,sys\nfrom stream_protocol import read_image\n'
                'for line in sys.stdin:\n'
                ' c=json.loads(line); image=read_image(c)\n'
                ' print(json.dumps(image.tolist() if hasattr(image,"tolist") else image),flush=True)\n')
            for backend, name in [('fast','fast_worker.py'),('standard','resident_worker.py')]:
                (root/name).write_text(script)
                slot = ImageSlot(root/'image.bgr')
                image = np.arange(60,dtype=np.uint8).reshape(4,5,3)
                desc = slot.write(image)
                try:
                    request = json.dumps(dict(type='stream',image_slot=desc))+'\n'
                    request += json.dumps(dict(type='stream',jpeg='legacy'))+'\n'
                    result = subprocess.run([sys.executable,str(Path(sam3d_bridge_entry.__file__)),
                        '--bootstrap',str(root),backend],input=request,text=True,capture_output=True,
                        timeout=10,env=dict(os.environ,WT901_SAM_IMAGE_SLOT=str(slot.path)))
                    self.assertEqual(result.returncode,0,result.stderr)
                    rows=result.stdout.splitlines()
                    np.testing.assert_array_equal(json.loads(rows[0]),image)
                    self.assertEqual(json.loads(rows[1]),'legacy')
                finally:slot.close()

    def test_full_bridge_result_timestamps_and_shutdown(self):
        for packaged in (True, False):
            with self.subTest(packaged=packaged):
                self.run_full_bridge(packaged=packaged)

    def run_full_bridge(self, *, packaged):
        from optusbproj_ubuntu.sam3d_worker import SAM3DWorker
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            core = root/'studio/core' if packaged else root
            body = root/'studio/body' if packaged else root
            if packaged:
                for package in (core, body):
                    package.mkdir(parents=True)
                    (package/'__init__.py').touch()
                (root/'studio/__init__.py').touch()
            (core/'launch_config.py').write_text(
                'class LaunchConfig:\n'
                ' config_id="test"\n'
                ' @classmethod\n'
                ' def from_dict(cls,data):\n'
                '  obj=cls();obj.backend=data["backend"];obj.data=dict(data,backbone_precision="fp16");return obj\n'
                ' def to_dict(self):return self.data\n')
            (core/'backends.py').write_text(
                'BACKENDS={"fast":{"launcher":"unused"}}\n'
                'def missing_resources(*args):return []\n')
            (root/'studio_paths.py').write_text(
                'import os,sys\nfrom pathlib import Path\n'
                'def path(key):return Path(sys.executable)\n'
                'def environment(kind):return dict(os.environ)\n')
            (core/'stream_protocol.py').write_text('def read_image(command):raise ValueError("raw required")\n')
            protocol = 'studio.core.stream_protocol' if packaged else 'stream_protocol'
            (body/'fast_worker.py').write_text(f'from {protocol} import read_image\n' + '''import json,os,sys
from pathlib import Path
import numpy as np
config=json.loads(Path(os.environ['BODYSTUDIO_CONFIG']).read_text())
assert config['backbone_precision']=='fp16'
def emit(kind,**kw):
 print('@@SAM3D '+json.dumps(dict(type=kind,session_id=os.environ['BODYSTUDIO_SESSION'],config_id='test',**kw)),flush=True)
emit('ready',actual_config=config,runtime_status={'feedback_cache':{'enabled':True}})
for line in sys.stdin:
 c=json.loads(line); image=read_image(c)
 assert image.shape==(24,32,3)
 np.savez(Path(c['output'])/'mesh.npz',pred_keypoints_3d=np.ones((70,3)),
  pred_keypoints_2d=np.ones((70,2)),pred_global_rots=np.tile(np.eye(3),(127,1,1)),pred_joint_coords=np.zeros((127,3)))
 assert c['runtime_status']
 emit('stream_mesh',job=c['job'],inference_seconds=.001,worker_seconds=.002,
  runtime_status={'feedback_cache':{'enabled':True,'last':{'computations':3,'hits':2}}})
''')
            settings=dict(studio=str(root),signature='test',launcher='unused',config=dict(backend='fast',mode='body'))
            worker=SAM3DWorker(settings=settings,vision_epoch='test')
            calibration=dict(color_intrinsic=dict(width=32,height=24,fx=30,fy=30,cx=16,cy=12),color_distortion={})
            from optusbproj_ubuntu.fusion_capture import CameraObservation
            frame=None
            def ready(message):
                if '等待相机帧' in message:
                    nonlocal frame
                    frame=CameraObservation(time.monotonic_ns(), 'orbbec',
                        np.zeros((24,32,3),np.uint8),None,None,
                        camera_calibration=calibration,camera_timing={})
                    worker.submit(frame)
            events=[];errors=[]
            def trace(event):
                events.append(event)
                if event['event']=='sam_published':worker.stop()
            worker.status.connect(ready);worker.error.connect(errors.append);worker.diagnostic_sink=trace
            with patch.dict(os.environ,WT901_SAM_TRANSPORT='raw'):
                worker.run()
            self.assertFalse(errors,errors)
            result=worker.take_latest()
            self.assertIsNotNone(result)
            self.assertEqual(result.captured_mono_ns,frame.captured_mono_ns)
            self.assertTrue(result.valid.all())
            self.assertEqual(result.diagnostics['sam_transport']['transport'],'raw')
            runtime=result.diagnostics['sam_runtime']
            self.assertTrue(runtime['sources_stable_during_load'])
            self.assertTrue(runtime['ready_status']['feedback_cache']['enabled'])
            self.assertEqual(runtime['frame_status']['feedback_cache']['last'],dict(computations=3,hits=2))
            self.assertEqual(runtime['status_frame_index'],1)
            self.assertIn(str((body/'fast_worker.py').relative_to(root)),runtime['implementation']['files'])
            self.assertIn(str((core/'stream_protocol.py').relative_to(root)),runtime['implementation']['files'])
            self.assertNotIn('sam_runtime',result.diagnostics['sam_transport'])
            self.assertIsNone(worker.process)


if __name__ == '__main__':unittest.main()
