"""Deterministic rates and local loopback only; no IMU or robot commands."""
import socket
import time
import unittest
from wt901.gui_udp import GuiUdpSource
from wt901.receive_stats import ReceiveRateTracker


class ReceiveRateTests(unittest.TestCase):
    def test_warmup_fixed_window_and_independent_devices(self):
        tracker = ReceiveRateTracker()
        for i in range(151):
            tracker.record("fast", i / 50)
            if i % 5 == 0:
                tracker.record("slow", i / 50)
        stats = tracker.snapshot(3)
        self.assertEqual(stats["fast"].rate_hz, 50)
        self.assertEqual(stats["slow"].rate_hz, 10)
        self.assertEqual(stats["fast"].age_ms, 0)
        tracker.record("new", 3)
        self.assertIsNone(tracker.snapshot(3.5)["new"].rate_hz)

    def test_no_new_packets_decay_to_zero_and_age_grows(self):
        tracker = ReceiveRateTracker()
        tracker.record("device", 0)
        tracker.record("device", 0.5)
        self.assertEqual(tracker.snapshot(2)["device"].rate_hz, 0.5)
        stale = tracker.snapshot(3)["device"]
        self.assertEqual(stale.rate_hz, 0)
        self.assertEqual(stale.age_ms, 2500)
        self.assertEqual(len(tracker._samples["device"]), 0)
        tracker.record("device", 4)
        self.assertEqual(tracker.snapshot(4)["device"].rate_hz, 0.5)

    def test_batched_packets_all_count_not_gui_ticks(self):
        tracker = ReceiveRateTracker()
        tracker.record("device", 0)
        for _ in range(100):
            tracker.record("device", 1)
        self.assertEqual(tracker.snapshot(2)["device"].rate_hz, 50)

    def test_empty_and_invalid_window(self):
        self.assertEqual(ReceiveRateTracker().snapshot(10), {})
        with self.assertRaises(ValueError):
            ReceiveRateTracker(0)

    def test_outages_follow_device_period_and_count_completed_and_active_gaps(self):
        tracker = ReceiveRateTracker()
        tracker.set_outage_period("fast", 10)
        tracker.set_outage_period("slow", 20)
        self.assertIsNone(tracker.outages("fast", 1).age_ms)
        for device in ("fast", "slow"):
            tracker.record(device, 2, arrival_s=1)
            tracker.record(device, 2, arrival_s=1.010)
        self.assertEqual(tracker.outages("fast", 1.020).count, 0)
        tracker.record("fast", 2, arrival_s=1.021)
        tracker.record("fast", 2, arrival_s=1.056)
        active = tracker.outages("fast", 1.077)
        self.assertEqual((active.count, active.missed), (3, 6))
        self.assertEqual([event.missed for event in active.recent], [2, 3, 1])
        self.assertIsNone(active.recent[0].recovered_s)
        self.assertAlmostEqual(active.recent[1].started_s, 1.031)
        self.assertAlmostEqual(active.longest_ms, 35)
        self.assertEqual(tracker.outages("slow", 1.029).count, 0)
        tracker.record("fast", 2, arrival_s=1.077)
        recovered = tracker.outages("fast", 1.077)
        self.assertEqual((recovered.count, recovered.missed), (3, 6))
        self.assertEqual(recovered.recent[0].recovered_s, 1.077)
        self.assertEqual(active.gap_bins, (0, 0, 0, 1, 1, 0, 0, 0, 0, 1))
        self.assertEqual(recovered.gap_bins, (0, 0, 0, 1, 1, 0, 0, 0, 1, 1))
        self.assertEqual(sum(tracker.outages("slow", 1.029).gap_bins), 1)

    def test_outage_history_is_bounded_and_rate_changes_restart_the_baseline(self):
        tracker = ReceiveRateTracker()
        tracker.set_outage_period("device", 10)
        for i in range(26):
            tracker.record("device", i * 0.030)
        tracker.set_outage_period("device", 10)
        stats = tracker.outages("device", 0.75)
        self.assertEqual((stats.count, stats.missed, len(stats.recent)), (25, 50, 20))
        tracker.reset_outages("device")
        self.assertIsNone(tracker.outages("device", 0.75).age_ms)
        self.assertEqual(sum(tracker.outages("device", 0.75).gap_bins), 0)
        self.assertEqual(tracker.snapshot(0.75)["device"].packets_in_window, 26)
        tracker.record("device", 1)
        tracker.set_outage_period("device", 20)
        self.assertIsNone(tracker.outages("device", 1).age_ms)
        tracker.set_outage_period("device", 0)
        self.assertIsNone(tracker.outages("device", 1))

    def test_udp_counts_only_parsed_attitude_packets_without_consuming(self):
        source = GuiUdpSource(port=0, host="127.0.0.1")
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        raw = b"WT5500011381" + bytes(40) + b"\r\n"
        try:
            sender.sendto(b"garbage", source.sock.getsockname())
            sender.sendto(raw + raw, source.sock.getsockname())
            sender.sendto(raw, source.sock.getsockname())
            packets = []
            deadline = time.monotonic() + 1
            while len(packets) < 3 and time.monotonic() < deadline:
                packets.extend(source.poll())
            self.assertEqual(len(packets), 3)
            stats = source.receive_stats()["WT5500011381"]
            self.assertEqual(stats.packets_in_window, 3)
            self.assertIsNone(stats.rate_hz)
            self.assertEqual(source.receive_stats()["WT5500011381"].packets_in_window, 3)
            self.assertEqual(source.poll(), [])
            self.assertEqual(source.latest_packet("WT5500011381"), packets[-1])
        finally:
            sender.close()
            source.close()

    def test_udp_outage_uses_arrival_gap_when_packets_are_read_in_one_poll(self):
        device = "WT5500011381"
        raw = device.encode() + bytes(40) + b"\r\n"
        source = GuiUdpSource(port=0, host="127.0.0.1")
        try:
            source.set_receive_period(device, 10)
            if source._kernel_stamp_option is None:
                self.skipTest("Socket arrival timestamps unavailable")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.sendto(raw, source.sock.getsockname())
                time.sleep(0.04)
                sender.sendto(raw, source.sock.getsockname())
            self.assertEqual(len(source.poll()), 2)
            stats = source.receive_outages(device, time.monotonic())
            self.assertGreaterEqual(stats.longest_ms, 35)
            self.assertTrue(any(event.recovered_s is not None and event.missed >= 3
                                for event in stats.recent))
        finally:
            source.close()

    def test_udp_poll_timed_returns_monotonic_kernel_arrival_timestamps_and_large_rcvbuf(self):
        device = "WT5500011381"
        raw = device.encode() + bytes(40) + b"\r\n"
        source = GuiUdpSource(port=0, host="127.0.0.1")
        try:
            self.assertGreaterEqual(source.sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF), 1 << 20)
            if source._kernel_stamp_option is None:
                self.skipTest("Socket arrival timestamps unavailable")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.sendto(raw, source.sock.getsockname())
                time.sleep(0.03)
                sender.sendto(raw + raw, source.sock.getsockname())
            timed = source.poll_timed()
            self.assertEqual(len(timed), 3)
            stamps = [ts for ts, _ in timed]
            # First vs second reflects true ~30 ms arrival separation even in a single poll.
            self.assertGreaterEqual((stamps[1] - stamps[0]) / 1e6, 20.0)
            # Coalesced packets in the same datagram remain strictly monotonic.
            self.assertGreater(stamps[2], stamps[1])
        finally:
            source.close()
