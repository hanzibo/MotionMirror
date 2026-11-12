import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from optusbproj_ubuntu import sam3d_bridge_entry

from optusbproj_ubuntu.scene_pipeline import visual_pipeline, solve_pipeline
from optusbproj_ubuntu.scene_robot_state import Mailbox
from test_sam_pose_runtime import prepared


class PipelineTests(unittest.TestCase):
    def test_bridge_instruments_unmodified_worker_without_model(self):
        emitted = []
        protocol = SimpleNamespace(read_image=lambda command: 'image')
        def original_emit(command, person, faces, seconds, camera, began, emit, *args, **kwargs):
            emit('stream_mesh', job=command['job'], inference_seconds=seconds)
        protocol.emit_mesh = original_emit
        def run_worker(*args, **kwargs):
            command = dict(type='stream', job='5')
            self.assertEqual(protocol.read_image(command), 'image')
            protocol.emit_mesh(command, None, None, .04, None, 0,
                               lambda kind, **values: emitted.append(values))
        with patch.dict('sys.modules', {'stream_protocol': protocol,
                                        'sam3d_transport': SimpleNamespace(read_slot=lambda *a: 'raw')}), \
             patch('sys.argv', ['bridge', '--run', '/tmp', 'fast']), \
             patch('sys.path', []), patch.object(sam3d_bridge_entry.runpy, 'run_path', side_effect=run_worker):
            sam3d_bridge_entry.main()
        timing = emitted[0]['wt901_timing']
        self.assertEqual(emitted[0]['job'], '5')
        self.assertLessEqual(timing['worker_read_completed_mono_ns'], timing['worker_export_started_mono_ns'])
        self.assertLessEqual(timing['worker_export_started_mono_ns'], timing['worker_emitted_mono_ns'])

    def test_frame_identity_and_independent_copies(self):
        estimate = SimpleNamespace(captured_mono_ns=1_000_000_000, diagnostics={
            'sam_transport': dict(session_id='run', job='4', inference_ms=40,
                published_mono_ns=1_100_000_000, gui_consumed_mono_ns=1_110_000_000,
                worker_timing={'worker_read_started_mono_ns':1_010_000_000},
                image_bytes=999999)})
        pipeline = visual_pipeline(estimate, {})
        sample = dict(at=1., pipeline=pipeline)
        result = solve_pipeline(sample, 1.15, 1.17)
        self.assertEqual(result['durations_ms']['capture_to_ik_ms'], 150)
        self.assertEqual(result['durations_ms']['gui_delivery_ms'], 10)
        self.assertEqual(result['job'], '4')
        self.assertNotIn('image_bytes', result)
        self.assertNotIn('ik_started_mono_ns', pipeline)
        self.assertEqual(sample['at'], 1.)
        json.dumps(result)
        self.assertNotIn('worker_roundtrip_ms', result['durations_ms'])

    def test_repeated_frame_keeps_mapping_time_and_capture_age(self):
        runtime, estimate = prepared()
        first, _ = runtime.sample(['left'], [])
        runtime.update(estimate)
        second, _ = runtime.sample(['left'], [])
        self.assertEqual(first['pipeline'], second['pipeline'])
        mailbox = Mailbox()
        mailbox.resume(first)
        snapshot = mailbox.get()[1]
        self.assertEqual(snapshot['at'], first['at'])
        self.assertNotIn('snapshot_published_mono_ns', first['pipeline'])
        self.assertIn('snapshot_published_mono_ns', snapshot['pipeline'])


if __name__ == '__main__':
    unittest.main()
