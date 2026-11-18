"""Timing contracts: newest frame selection and age accounting, no CUDA/model."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1]/'tools/benchmark_shared_gpu.py'
SPEC = importlib.util.spec_from_file_location('shared_gpu_benchmark', PATH)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


REPLAY_PATH = PATH.with_name('replay_curobo_scene.py')
REPLAY_SPEC = importlib.util.spec_from_file_location('curobo_scene_replay', REPLAY_PATH)
replay = importlib.util.module_from_spec(REPLAY_SPEC)
REPLAY_SPEC.loader.exec_module(replay)


class TimingTests(unittest.TestCase):
    def test_replay_limits_speed_and_caps_scheduler_stalls(self):
        import numpy as np
        target = np.full(12, 10.)
        q = replay.bounded_step(np.zeros(12), target, .02)
        np.testing.assert_allclose(np.rad2deg(q), [2.4]*4+[4.8]*2+[2.4]*4+[4.8]*2)
        stalled = replay.bounded_step(np.zeros(12), target, 1.)
        np.testing.assert_allclose(np.rad2deg(stalled), [6.]*4+[12.]*2+[6.]*4+[12.]*2)
        np.testing.assert_array_equal(replay.bounded_step(np.zeros(12), target, -1), np.zeros(12))

    def test_latest_capture_never_future_and_skips_old_inputs(self):
        origin = 1_000_000_000
        for elapsed in (0, 1, 33_333_333, 33_333_334, 70_000_000, 20_123_456_789):
            frame, stamp = benchmark.virtual_frame(origin+elapsed, origin, 599)
            self.assertLessEqual(stamp, origin+elapsed)
            self.assertLess(origin+elapsed-stamp, 33_333_335)
            self.assertTrue(0 <= frame < 599)
        frame, _ = benchmark.virtual_frame(origin+70_000_000, origin, 599)
        self.assertEqual(frame, 2)

    def test_event_trigger_consumes_once_and_overwrites_busy_slot(self):
        snapshot = dict(generation=1, job=-1)
        self.assertFalse(benchmark.event_pending(snapshot, None))
        snapshot['job'] = 10
        self.assertTrue(benchmark.event_pending(snapshot, None))
        consumed = (1, 10)
        self.assertFalse(benchmark.event_pending(snapshot, consumed))
        # While job 10 runs, jobs 11 and 12 arrive; only newest 12 remains.
        snapshot['job'] = 12
        self.assertTrue(benchmark.event_pending(snapshot, consumed))
        self.assertFalse(benchmark.event_pending(snapshot, (1, 12)))
        # A restarted phase has an independent consumption identity.
        snapshot['generation'] = 2
        self.assertTrue(benchmark.event_pending(snapshot, (1, 12)))

    def test_held_target_ages_are_counted_and_old_phase_is_excluded(self):
        rows = [dict(job=1, sam_done_ns=100_000_000, captured_ns=0, end_ns=end)
                for end in (120_000_000, 260_000_000, 510_000_000)]
        rows.append(dict(job=0, sam_done_ns=0, captured_ns=0, end_ns=900_000_000))
        result = benchmark.freshness_metrics(rows, 50_000_000)
        self.assertEqual(result['freshness_samples'], 3)
        self.assertEqual(result['results_older_than_250ms'], 2)
        self.assertEqual(result['results_older_than_500ms'], 1)
        self.assertEqual(result['source_age_at_every_ik_ms']['max'], 510)


if __name__ == '__main__':
    unittest.main()
