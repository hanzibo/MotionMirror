import unittest
from types import SimpleNamespace as NS
from optusbproj_ubuntu.imu_configuration import change_block_reason, pending_setting_reason
from wt901_viz.yaw_guard import PacketClock


class ConfigurationTests(unittest.TestCase):
    def test_runtime_gates_and_idle_connected_windows(self):
        cases = [dict(recorder=object()), dict(session=object()),
                 dict(_record_start_deadline=0),
                 dict(calibration_dialog=NS(isVisible=lambda:True)),
                 dict(camera_calibration_dialog=NS(isVisible=lambda:True)),
                 dict(x1_preview_dialog=NS(sender=object())),
                 dict(x1_preview_dialog=NS(recorder=object())),
                 dict(scene_robot_dialog=NS(timer=NS(isActive=lambda:True))),
                 dict(real_robot_dialog=NS(busy=True)),
                 dict(real_robot_dialog=NS(worker=NS(hand_snapshot=lambda:{'left':{'mode':'follow'}}))),
                 dict(real_robot_dialog=NS(auto_start=NS(pending=True)))]
        for state in cases:
            with self.subTest(state=state):self.assertTrue(change_block_reason(NS(**state)))
        # QObject.sender is a method; it must not be mistaken for a live sender.
        class Idle:
            def sender(self):return None
        self.assertEqual(change_block_reason(NS(x1_preview_dialog=Idle())), '')
        self.assertEqual(change_block_reason(NS(real_robot_dialog=NS(busy=False))), '')

    def test_pending_setting_blocks_starts_and_algorithm_but_not_its_own_transaction(self):
        w = NS(settings_dialog=NS(setting=object(),calibration=None))
        self.assertTrue(pending_setting_reason(w))
        self.assertTrue(change_block_reason(w))
        self.assertFalse(change_block_reason(w,include_settings=False))

    def test_duplicate_reordered_and_resynchronized_timestamps_do_not_invent_dt(self):
        def packet(ms):return NS(hour=0,minute=0,second=ms//1000,millisecond=ms%1000)
        clock = PacketClock(skip_resync=True)
        self.assertEqual(clock.elapsed(packet(1000)),0)
        self.assertAlmostEqual(clock.elapsed(packet(1010)),.01)
        self.assertIsNone(clock.elapsed(packet(1010)))
        self.assertIsNone(clock.elapsed(packet(1005)))
        self.assertAlmostEqual(clock.elapsed(packet(1020)),.02)
        self.assertIsNone(clock.elapsed(packet(0)))
        self.assertAlmostEqual(clock.elapsed(packet(10)),.03)

    def test_duplicate_raw_packet_does_not_integrate_or_refresh_pose(self):
        import numpy as np
        from optusbproj_ubuntu.pose import PoseEngine, MAHONY, VENDOR_RPY
        e = PoseEngine({'left_hand':'A'})
        def packet(ms, yaw):
            return NS(device_id='A',roll=0.,pitch=0.,yaw=yaw,hour=0,minute=0,
                      second=0,millisecond=ms,gyro_x=0.,gyro_y=0.,gyro_z=90.,
                      acc_x=0.,acc_y=0.,acc_z=1.)
        e.feed(packet(0,0),received_at=10.)
        e.feed(packet(10,1),received_at=10.01)
        expected = {m:e.current_for('A',m).copy() for m in (MAHONY,VENDOR_RPY)}
        e.feed(packet(10,45),received_at=11.)
        self.assertEqual(e.received_at['A'],10.01)
        self.assertEqual(e.counts['A'],2)
        for mode, matrix in expected.items():np.testing.assert_allclose(e.current_for('A',mode),matrix)
        e.feed(packet(20,2),received_at=11.01)
        self.assertEqual(e.counts['A'],3)
