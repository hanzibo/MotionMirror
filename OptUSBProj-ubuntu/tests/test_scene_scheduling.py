"""Event delivery, output pacing and post-wait safety without scene RPC."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from optusbproj_ubuntu.sam_pose_runtime import SamObservationStale
from optusbproj_ubuntu.scene_robot_state import Mailbox, StaleImuInput
from optusbproj_ubuntu.scene_robot_runtime import SceneRuntime
from optusbproj_ubuntu.scene_robot_gui import SceneRobotDialog
from optusbproj_ubuntu.scene_hand import HandMailbox
from test_scene_services import scene_data


class SchedulingTests(unittest.TestCase):
    def test_notification_before_wait_is_not_lost_and_stop_wakes_waiter(self):
        box = Mailbox()
        revision = box.token()
        box.resume(dict(at=1.))
        self.assertTrue(box.wait_for_update(revision, 0))
        self.assertFalse(box.wait_for_update(box.token(), 0))
        revision = box.token()
        done = threading.Event()
        thread = threading.Thread(target=lambda: (box.wait_for_update(revision, 1), done.set()))
        thread.start()
        box.pause()
        self.assertTrue(done.wait(.5))
        thread.join()
        self.assertFalse(box.get()[0])

    def test_visual_callback_only_samples_active_visual_follow(self):
        dialog = SimpleNamespace(timer=Mock(), viewer=SimpleNamespace(motion_source='sam'), sample=Mock())
        dialog.timer.isActive.return_value = False
        SceneRobotDialog.on_visual_pose(dialog)
        dialog.sample.assert_not_called()
        dialog.timer.isActive.return_value = True
        dialog.viewer.motion_source = 'imu'
        SceneRobotDialog.on_visual_pose(dialog)
        dialog.sample.assert_not_called()
        for source in ('sam', 'sam_hand_imu'):
            dialog.viewer.motion_source = source
            SceneRobotDialog.on_visual_pose(dialog)
        self.assertEqual(dialog.sample.call_count, 2)

    def run_flow(self, action=None):
        now = [10.]
        box = Mailbox()
        bridge = Mock()
        bridge.data = scene_data()
        bridge.hand_angles = {}
        sends, failures, solves = [], [], []
        stopped = [False]
        def exchange(targets=None):
            if targets is not None:sends.append(now[0])
            return ({s:np.asarray(a['q']) for s,a in bridge.data['arms'].items()}
                    if targets is None else targets)
        bridge.exchange.side_effect = exchange
        def solve(sample, previous, *args):
            solves.append(now[0])
            now[0] += .005 if len(solves)==1 else .001
            return SimpleNamespace(targets=previous, errors={}, segment_errors={}, side_ms={},
                palm_targets={s:None for s in previous}, relative_targets={s:None for s in previous}, step=.01)
        def sleep(ms):
            now[0] += ms/1000
            if action and len(solves)==2:action(box, now)
        def wake(revision, timeout):
            now[0] += .001  # New input wakes before the normal 50 ms tick.
            box.set(True, dict(at=now[0]))
            if len(solves)>=3 or (action and len(solves)>=2):stopped[0]=True
        def report(row):
            if row.get('connected'):box.resume(dict(at=now[0]))
        with tempfile.TemporaryDirectory() as folder, patch(
                'optusbproj_ubuntu.scene_robot_runtime.SceneSolver') as solver:
            solver.return_value.solve.side_effect = solve
            SceneRuntime(23000, box, 120, None, True, 240, HandMailbox(), report,
                failures.append, lambda:stopped[0], sleep,
                clock=lambda:now[0], bridge_factory=lambda port:bridge,
                log_folder=folder, wait_update=wake).run()
            rows = [json.loads(line) for line in next(Path(folder).glob('*.jsonl')).read_text().splitlines()]
        self.assertFalse(failures)
        return sends, solves, rows

    def test_early_solve_does_not_increase_send_rate(self):
        sends, solves, rows = self.run_flow()
        self.assertEqual(len(sends), 3)
        self.assertLess(solves[1]-sends[0], .05)
        self.assertTrue(all(b-a>=.05-1e-10 for a,b in zip(sends,sends[1:])))
        sent = [row for row in rows if 'target' in row]
        self.assertGreater(sent[1]['timing']['send_gate_wait_ms'], 0)
        self.assertAlmostEqual(sent[1]['timing']['ik_ms'], 1.)

    def test_stop_during_send_gate_discards_solved_target(self):
        sends, _, rows = self.run_flow(lambda box, now:box.pause())
        self.assertEqual(len(sends), 1)
        self.assertTrue(any(row.get('outcome')=='sending_stopped' for row in rows))

    def test_age_is_checked_again_after_send_gate(self):
        def expire(box, now):now[0] += .3
        sends, _, rows = self.run_flow(expire)
        self.assertEqual(len(sends), 1)
        self.assertTrue(any(row.get('outcome')=='solve_snapshot_expired' for row in rows))

    def test_gui_routes_long_sam_gap_to_hold_only_in_visual_demo(self):
        cases = (
            ('sam', True, SamObservationStale('SAM', '图像采集', 1.038), True),
            ('sam_hand_imu', True, SamObservationStale('SAM', '图像采集', 1.038), True),
            ('sam', False, SamObservationStale('SAM', '图像采集', 1.038), False),
            ('sam', True, SamObservationStale('SAM', '图像采集', -.2), False),
            ('sam_hand_imu', True, StaleImuInput('right_hand', 'imu', 1.038), False),
            ('sam', True, ValueError('SAM 会话变化'), False),
        )
        for source, checked, error, expect_hold in cases:
            with self.subTest(source=source, checked=checked, error=str(error)):
                dialog = SimpleNamespace(
                    viewer=SimpleNamespace(motion_source=source), demo_hold=Mock(),
                    timer=Mock(), manual=Mock(), mailbox=Mailbox(), halt=Mock(), status=Mock(),
                    selected=lambda: (['left'], []),
                )
                dialog.demo_hold.isChecked.return_value = checked
                dialog.timer.isActive.return_value = True
                dialog.mailbox.resume(dict(at=10., source_frame_ns=10_000_000_000))
                dialog.visual_demo_enabled = lambda: SceneRobotDialog.visual_demo_enabled(dialog)
                dialog.on_sam_frame_unavailable = lambda reason: SceneRobotDialog.on_sam_frame_unavailable(dialog, reason)
                with patch('optusbproj_ubuntu.scene_robot_gui.selected_sample', side_effect=error):
                    SceneRobotDialog.sample(dialog)
                if expect_hold:
                    enabled, sample, _, hold = dialog.mailbox.read()
                    self.assertTrue(enabled)
                    self.assertIsNone(sample)
                    self.assertIn('1038 ms', hold.reason)
                    dialog.halt.assert_not_called()
                else:
                    dialog.halt.assert_called_once()
                    self.assertIsNone(dialog.mailbox.read()[3])

    def test_demo_rejects_inflight_ik_brakes_holds_and_resumes_from_rest(self):
        for source in ('sam', 'sam_hand_imu'):
            with self.subTest(source=source):
                self.run_visual_demo(source)

    def run_visual_demo(self, source):
        now = [10.]
        box = Mailbox()
        bridge = Mock(data=scene_data(), hand_angles={})
        angles = {s:np.asarray(a['q'], dtype=float) for s,a in bridge.data['arms'].items()}
        initial = angles['left'][0]
        writes, solves, failures, statuses = [], [], [], []

        def exchange(targets=None):
            if targets is not None:
                angles.update(targets)
                writes.append((now[0], float(angles['left'][0])))
            return {s:q.copy() for s,q in angles.items()}

        def sample(at):
            return dict(at=at, source_frame_ns=round(at*1e9), source_kind=source,
                        sam_single_person=at < 10.9 or at >= 11.3, visual_demo=True)

        def solve(data, previous, *args):
            solves.append(now[0])
            target = previous['left'].copy()
            target[0] = initial + (.8 if now[0] < 11.3 else -.8)
            if len(solves) == 6:
                box.hold_visual('多人', data['source_frame_ns'])
                target[0] = initial - .8  # This result was in flight at hold entry.
            return SimpleNamespace(targets={'left':target}, errors={}, segment_errors={}, side_ms={},
                                   palm_targets={'left':None}, relative_targets={'left':None}, step=.01)

        def sleep(ms):
            now[0] += ms/1000
            if now[0] < 10.24 or now[0] >= 10.95:
                box.set(True, sample(now[0]))

        def report(row):
            if row.get('connected'):
                box.resume(sample(now[0]))
            if 'visual_demo_status' in row:
                statuses.append(row['visual_demo_status'])

        bridge.exchange.side_effect = exchange
        with patch('optusbproj_ubuntu.scene_robot_runtime.SceneSolver') as solver, \
             patch('time.monotonic_ns', side_effect=lambda:round(now[0]*1e9)):
            solver.return_value.solve.side_effect = solve
            SceneRuntime(23000, box, 120, None, False, 240, HandMailbox(), report,
                         failures.append, lambda:now[0] > 11.5, sleep,
                         clock=lambda:now[0], bridge_factory=lambda port:bridge).run()
        self.assertFalse(failures)
        self.assertTrue(any('减速' in status for status in statuses))
        self.assertTrue(any('保持' in status for status in statuses))
        self.assertTrue(any('恢复' in status for status in statuses))
        self.assertFalse(any(10.9 < at < 11.3 for at,_ in writes))
        self.assertFalse(any(10.9 < at < 11.3 for at in solves))
        self.assertTrue(all(b-a>=.05-1e-10 for (a,_),(b,_) in zip(writes,writes[1:])))
        held = [q for at,q in writes if at < 11.3][-1]
        resumed = [q for at,q in writes if at >= 11.3][0]
        self.assertGreater(held, initial)
        self.assertAlmostEqual(held-resumed, .5*np.deg2rad(240)*.05**2)


if __name__ == '__main__':
    unittest.main()
