"""SDK simulation only: no camera, GPU, or physical robot is opened."""
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import numpy as np
from optusbproj_ubuntu import orbbec_process as capture


class RGBOnlySDKTests(unittest.TestCase):
    def test_receiver_owns_rgb_and_preserves_legacy_rgbd_layout(self):
        import json
        import sys
        from optusbproj_ubuntu.orbbec_worker import OrbbecWorker
        for mode in ('rgb', 'rgbd'):
            with self.subTest(mode=mode):
                rgb = np.arange(36, dtype=np.uint8).reshape(3,4,3)
                arrays = [rgb]
                if mode == 'rgbd':
                    arrays += [np.ones((3,4),np.uint16),np.ones((3,4),np.float32)]
                calibration = dict(color_intrinsic={'fx':12.},color_distortion={},capture_mode=mode)
                def popen(command, **kwargs):
                    self.assertEqual(command[command.index('--mode')+1], mode)
                    path = Path(command[command.index('--buffer')+1])
                    layouts, offset = [], 0
                    for array in arrays:
                        layouts.append(dict(shape=list(array.shape),dtype=array.dtype.str,offset=offset))
                        offset += array.nbytes
                    path.write_bytes(b''.join(a.tobytes() for a in arrays))
                    ready = dict(type='ready',layouts=layouts,nbytes=offset,calibration=calibration)
                    frame = dict(type='frame',timing={'host_received_mono_ns':123,'color_device_us':456})
                    return NS(stdout=io.StringIO(''.join('@RGBD@'+json.dumps(e)+'\n' for e in (ready,frame))),
                              stdin=io.StringIO(),poll=lambda:0,wait=lambda **kw:0)
                worker = OrbbecWorker(Path(sys.executable), mode=mode)
                errors, delivered = [], []
                worker.error.connect(errors.append)
                worker.set_pose_sink(delivered.append)
                with patch('optusbproj_ubuntu.orbbec_worker.subprocess.Popen', side_effect=popen):
                    worker.run()
                self.assertFalse(errors, errors)
                result = worker.take_latest()
                self.assertIs(result, delivered[0])
                np.testing.assert_array_equal(result.frame_rgb, rgb)
                self.assertEqual(result.captured_mono_ns, 123)
                self.assertEqual(result.calibration, calibration)
                self.assertEqual(result.timing['color_device_us'], 456)
                self.assertEqual(result.rgbd is None, mode == 'rgb')
                self.assertIsNone(worker.take_latest())

    def test_only_color_enabled_and_single_lossless_slot(self):
        rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        intrinsic = NS(width=4, height=3, fx=10, fy=11, cx=2, cy=1)
        distortion = NS(model='brown', **dict.fromkeys(('k1','k2','k3','k4','k5','k6','p1','p2'), 0.))
        profile = Mock()
        profile.get_width.return_value = 4
        profile.get_height.return_value = 3
        profile.get_fps.return_value = 30
        profile.get_format.return_value = 'RGB'
        profile.get_intrinsic.return_value = intrinsic
        profile.get_distortion.return_value = distortion
        frame = Mock()
        frame.get_data.return_value = rgb.tobytes()
        frame.get_height.return_value = 3
        frame.get_width.return_value = 4
        frame.get_format.return_value = 'RGB'
        frame.get_index.side_effect = [1, 2]
        frame.get_timestamp_us.return_value = 123
        frame.get_system_timestamp_us.return_value = 456
        frame.get_global_timestamp_us.return_value = 789
        frames = Mock()
        frames.get_color_frame.return_value = frame
        pipeline = Mock()
        pipeline.get_stream_profile_list.return_value.get_default_video_stream_profile.return_value = profile
        pipeline.wait_for_frames.return_value = frames
        info = pipeline.get_device.return_value.get_device_info.return_value
        for method in ('get_name','get_serial_number','get_firmware_version','get_connection_type'):
            getattr(info, method).return_value = 'fake'
        config, align = Mock(), Mock()
        sdk = NS(Pipeline=Mock(return_value=pipeline), Config=Mock(return_value=config),
                 AlignFilter=align, OBSensorType=NS(COLOR_SENSOR='color',DEPTH_SENSOR='depth'),
                 OBStreamType=NS(COLOR_STREAM='color'),
                 OBFrameAggregateOutputMode=NS(FULL_FRAME_REQUIRE='full'),
                 OBFormat=NS(RGB='RGB',MJPG='MJPG',BGR='BGR',YUYV='YUYV'),
                 get_version=lambda:'fake')
        events, pixels = [], []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'slot.bin'
            def send(event):
                events.append(event)
                if event['type'] == 'frame':
                    pixels.append(path.read_bytes())
            with patch.dict('sys.modules', pyorbbecsdk=sdk), \
                 patch.object(capture.signal, 'signal'), \
                 patch.object(capture.sys, 'stdin', io.StringIO('ACK\nSTOP\n')), \
                 patch.object(capture.select, 'select', return_value=([1],[],[])), \
                 patch.object(capture, 'PhaseRateLimiter') as limiter, \
                 patch.object(capture, 'send', side_effect=send):
                limiter.return_value.accept.return_value = True
                capture.run(NS(mode='rgb', fps=30, warmup=0, buffer=str(path)))
        pipeline.get_stream_profile_list.assert_called_once_with('color')
        config.enable_stream.assert_called_once_with(profile)
        config.set_frame_aggregate_output_mode.assert_not_called()
        pipeline.enable_frame_sync.assert_not_called()
        pipeline.get_camera_param.assert_not_called()
        frames.get_depth_frame.assert_not_called()
        align.assert_not_called()
        pipeline.stop.assert_called_once()
        ready = events[0]
        self.assertEqual(len(ready['layouts']), 1)
        self.assertEqual(ready['nbytes'], rgb.nbytes)
        self.assertEqual(ready['calibration']['color_intrinsic']['fx'], 10)
        self.assertNotIn('depth_intrinsic', ready['calibration'])
        self.assertFalse(ready['calibration']['frame_sync'])
        self.assertEqual(pixels, [rgb.tobytes(), rgb.tobytes()])
        timing = events[1]['timing']
        self.assertEqual(timing['color_device_us'], 123)
        self.assertNotIn('depth_converted_mono_ns', timing)
        self.assertNotIn('valid_depth_fraction', timing)


if __name__ == '__main__':
    unittest.main()
