"""Calibrated webcam contracts; no camera, GPU or model needed."""
import io
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import numpy as np
from optusbproj_ubuntu import webcam_process as capture
from optusbproj_ubuntu.fusion_capture import CameraObservation
from optusbproj_ubuntu.fusion_recording import FusionSessionRecorder
from optusbproj_ubuntu.fusion_replay import FusionSessionReplay
from optusbproj_ubuntu.sam3d_transport import Undistorter


class WebcamCaptureTests(unittest.TestCase):
    def test_rectified_frame_not_resampled_again(self):
        rgb = np.zeros((3,4,3),np.uint8)
        with patch('cv2.remap') as remap:
            self.assertIs(Undistorter().apply(rgb,np.eye(3),np.zeros(8)),rgb)
            remap.assert_not_called()

    def _capture(self, folder, *, mismatch=False, packaged=False):
        module = 'webcam_camera_worker'
        if packaged:
            package = Path(folder)/'studio'
            package.mkdir()
            (package/'__init__.py').touch()
            module = 'studio.cameras.webcam_camera_worker'
        intrinsic=dict(width=4,height=3,fx=10.,fy=11.,cx=2.,cy=1.)
        original=dict(color_intrinsic=intrinsic,color_distortion=dict(model='BROWN_CONRADY',k1=.1),device='/dev/fake')
        camera=Mock();camera.get.return_value=30.
        raw=np.zeros((6,8,3) if mismatch else (3,4,3),np.uint8);raw[:,:,0]=17
        camera.read.return_value=(True,raw)
        events=[];pixels=[];buffer=Path(folder)/'slot'
        def send(event):
            events.append(event)
            if event['type']=='frame':pixels.append(buffer.read_bytes())
        # Send, drain while busy, ACK + send latest, STOP.
        poll=[([],[],[]),([],[],[]),([sys.stdin],[],[]),([sys.stdin],[],[])]
        def after_read(*_):
            self.assertGreater(camera.read.call_count, 0, '必须在 USB read 后检查 ACK')
            return poll.pop(0)
        with patch.dict('sys.modules',{
                'studio_paths':NS(path=lambda key:Path(folder)/'calibration.json'),
                module:NS(load_calibration=lambda path:(original,np.array([[10,0,2],[0,11,1],[0,0,1]],float),np.zeros(8),'digest'))}), \
                patch.object(capture.cv2,'VideoCapture',return_value=camera), \
                patch.object(capture.signal,'signal'), \
                patch.object(capture.select,'select',side_effect=after_read), \
                patch.object(capture.sys,'stdin',io.StringIO('ACK\nSTOP\n')), \
                patch.object(capture,'PhaseRateLimiter',return_value=NS(accept=lambda t:True)), \
                patch.object(capture,'send',side_effect=send):
            try:capture.run(NS(studio=folder,buffer=str(buffer),fps=30,warmup=0))
            finally:camera.release.assert_called_once()
        return original,events,pixels,raw

    def test_capture_drains_busy_frames_and_preserves_rectified_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            original,events,pixels,raw=self._capture(folder)
            metadata=events[0]['calibration']
            self.assertEqual(metadata['camera_source'],'calibrated_webcam')
            self.assertEqual(metadata['color_intrinsic'],original['color_intrinsic'])
            self.assertEqual(metadata['raw_color_distortion'],original['color_distortion'])
            self.assertTrue(metadata['rgb_rectified']);self.assertFalse(metadata['mirrored'])
            self.assertEqual(metadata['calibration_sha256'],'digest')
            self.assertEqual(metadata['color_distortion']['k1'],0)
            self.assertEqual(len(pixels),2)
            np.testing.assert_array_equal(np.frombuffer(pixels[0],np.uint8).reshape(raw.shape)[:,:,2],raw[:,:,0])
            self.assertEqual([e['timing']['color_index'] for e in events if e['type']=='frame'],[1,3])
            self.assertEqual(events[-1]['bridge_busy_skipped'],1)
            self.assertIsNotNone(events[-2]['timing']['measured_capture_fps'])
            self.assertIsNotNone(events[-2]['timing']['measured_output_fps'])

    def test_resolution_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'分辨率'):self._capture(folder,mismatch=True)

    def test_packaged_studio_delivers_frames_using_its_calibration_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            _,events,pixels,_=self._capture(folder,packaged=True)
            self.assertEqual(events[0]['calibration']['calibration_sha256'],'digest')
            self.assertEqual(len(pixels),2)

    def test_record_replay_retains_identity_timing_and_no_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            calibration=dict(camera_source='calibrated_webcam',capture_mode='rgb',
                color_intrinsic=dict(width=4,height=3,fx=10,fy=11,cx=2,cy=1),
                color_distortion={},rgb_rectified=True,calibration_sha256='digest',mirrored=False)
            recorder=FusionSessionRecorder(Path(folder),tail_trim_seconds=0)
            stamp=time.monotonic_ns()
            o=CameraObservation(stamp,'calibrated_webcam',np.zeros((3,4,3),np.uint8),None,None,
                camera_calibration=calibration,camera_timing=dict(host_received_mono_ns=stamp))
            recorder.write_camera(o);recorder.close()
            self.assertIsNone(recorder.error)
            self.assertFalse((recorder.path/'depth').exists())
            replay=FusionSessionReplay(recorder.path)
            try:
                replay.poll_timed(now=replay._started_at+1)
                result=replay.take_camera()[0]
                self.assertEqual(result.backend,'calibrated_webcam')
                self.assertEqual(result.calibration,calibration)
                self.assertEqual(result.timing,o.timing)
                self.assertIsNone(result.rgbd)
            finally:replay.close()


if __name__=='__main__':unittest.main()
