from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest
import time
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent))

from PySide6 import QtWidgets

from optusbproj_ubuntu.device_settings import DeviceSettingsDialog, Setting
from wt901.receive_stats import ReceiveRateTracker
from wt901.registers import (REG_ACCRANGE, REG_AXIS6, REG_BANDWIDTH,
                             REG_CALSW, REG_GYRORANGE, REG_ORIENT, REG_RATE)


class FakeSource:
    def __init__(self):
        self.reads = []
        self.writes = []
        self.online = {"WT5500011381": ("10.42.0.174", 0),
                       "WT5500011408": ("10.42.0.82", 0)}
        self.seen = self.online.copy()
        self.cadence = ReceiveRateTracker()

    def seen_devices(self, max_age=3.0):
        return self.seen if max_age == float("inf") else self.online

    def set_receive_period(self, device_id, period_ms):
        self.cadence.set_outage_period(device_id, period_ms)

    def receive_outages(self, device_id, now):
        return self.cadence.outages(device_id, now)

    def reset_receive_outages(self, device_id):
        self.cadence.reset_outages(device_id)

    def device_ip(self, device_id, max_age=3.0):
        if device_id not in self.online:
            raise RuntimeError("offline")
        return self.online[device_id][0]

    def read_registers(self, device_id, address):
        self.reads.append((device_id, address))

    def unlock(self, device_id, max_age=3.0):
        self.writes.append((device_id, "unlock"))

    def write_register(self, device_id, address, value, max_age=3.0):
        self.writes.append((device_id, address, value))


class DeviceSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.source = FakeSource()
        self.dialog = DeviceSettingsDialog(self.source)
        self.dialog.device_combo.setCurrentIndex(1)

    def tearDown(self):
        self.dialog.setting = None
        self.dialog.calibration = None
        self.dialog.close()

    def _finish_reads(self):
        self.dialog.on_replies([("WT5500011381", (0, 0, 0, 0))])
        self.dialog.on_replies([("WT5500011381", (3, 3, 3, 0))])
        self.dialog.on_replies([("WT5500011381", (0, 1, 0, 0))])
        self.dialog.on_replies([("WT5500011381", (20, 0, 0, 0))])

    def test_register_reads_are_sequential_and_target_specific(self):
        self.assertEqual(self.source.reads, [("WT5500011381", REG_CALSW)])
        self.dialog.on_replies([("WT5500011408", (9, 9, 9, 9))])
        self.assertEqual(self.dialog.waiting_address, REG_CALSW)
        self._finish_reads()
        self.assertEqual([address for _, address in self.source.reads],
                         [REG_CALSW, REG_BANDWIDTH, REG_ORIENT, REG_RATE])
        self.assertEqual(self.dialog.registers[REG_GYRORANGE], 3)
        self.assertEqual(self.dialog.registers[REG_ACCRANGE], 3)
        self.assertEqual(self.dialog.registers[REG_AXIS6], 1)
        self.assertEqual(self.dialog.rate.value(), 50.0)
        self.assertTrue(self.dialog.algorithm_button.isEnabled())

    def test_setting_reply_must_match_requested_value(self):
        self._finish_reads()
        self.dialog.setting = Setting(REG_AXIS6, 0, "融合算法")
        self.dialog.waiting_address = REG_AXIS6
        self.dialog.on_replies([("WT5500011381", (1, 0, 0, 0))])
        self.assertIn("未确认", self.dialog.status.text())
        self.assertIsNone(self.dialog.setting)

    def test_offline_device_keeps_history_and_can_reset_after_rate_readback(self):
        device = self.dialog.device_id
        self.assertIn("等待读取回传频率", self.dialog.outage_summary.text())
        self._finish_reads()
        now = time.monotonic()
        self.source.cadence.record(device, now - 0.065)
        self.dialog._show_outages(now)
        self.assertIn("50 Hz", self.dialog.outage_summary.text())
        self.assertIn("中断 1 次 · 超期 3 拍", self.dialog.outage_summary.text())
        self.assertEqual(self.dialog.outage_table.item(0, 1).text(), "尚未恢复")
        self.source.cadence.record(device, now)
        self.source.online.pop(device)
        self.dialog.refresh_devices()
        self.dialog._show_outages(now)
        self.assertEqual(self.dialog.device_id, device)
        self.assertIn("离线", self.dialog.device_combo.currentText())
        self.assertNotEqual(self.dialog.outage_table.item(0, 1).text(), "尚未恢复")
        chart = self.dialog.gap_chart
        self.assertEqual(chart._counts[-1], 1)
        self.assertFalse(chart.grab().isNull())
        self.dialog.reset_outages.click()
        self.assertEqual(self.dialog.outage_table.rowCount(), 0)
        self.assertEqual(sum(chart._counts), 0)
        self.assertIn("等待首包", self.dialog.outage_summary.text())

    def test_busy_device_cannot_be_switched(self):
        self.dialog.device_combo.setCurrentIndex(2)
        self.assertEqual(self.dialog.device_id, "WT5500011381")
        self.assertEqual(self.dialog.device_combo.currentData(), "WT5500011381")

    def test_rate_readback_notifies_only_matching_success_or_uncertainty(self):
        self._finish_reads()
        events = []
        self.dialog.sampling_changed.connect(lambda *args: events.append(args))
        for actual, expected in [(10, 10), (20, 0)]:
            self.dialog.setting = Setting(REG_RATE, 10, "100Hz")
            self.dialog.waiting_address = REG_RATE
            self.dialog.on_replies([("WT5500011408", (actual,))])
            self.assertIsNotNone(self.dialog.setting)
            self.dialog.on_replies([("WT5500011381", (actual,))])
            self.assertEqual(events[-1], ("WT5500011381", expected))
        self.dialog.setting = Setting(REG_RATE, 10, "100Hz")
        self.dialog.waiting_address = REG_RATE
        self.dialog.read_deadline = time.monotonic()-1
        self.dialog._tick()
        self.assertEqual(events[-1], ("WT5500011381", 0))

    def test_unsupported_rate_and_active_runtime_do_not_write(self):
        self._finish_reads()
        self.assertEqual(self.dialog.rate.minimum(), 10.)
        self.dialog._apply(Setting(REG_RATE, 500, "2Hz"))
        self.assertFalse(self.source.writes)
        with patch('optusbproj_ubuntu.device_settings.change_block_reason', return_value='随动中'):
            self.dialog._apply(Setting(REG_RATE, 10, "100Hz"))
            self.assertEqual(self.dialog.status.text(), '随动中')
            self.dialog.setting = Setting(REG_RATE, 10, "100Hz")
            self.dialog._write_setting(self.dialog.setting)
            self.assertIsNone(self.dialog.setting)
        self.assertFalse(self.source.writes)

    def test_reference_uses_selected_calsw_code(self):
        self.dialog.waiting_address = None
        self.dialog._reference_value = 0x04
        self.dialog.calibration = "reference_pending"
        self.dialog._enter_calibration("reference")
        self.assertIn(("WT5500011381", REG_CALSW, 0x04), self.source.writes)
        self.assertEqual(self.dialog.calibration, "reference")


if __name__ == "__main__":
    unittest.main()
