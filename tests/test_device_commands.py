"""Unit tests for WT901 time sync, broadcast IP, and read-only diagnostic decoders."""

from datetime import datetime
import socket
import time
import unittest
from unittest.mock import Mock, patch

from wt901.gui_udp import GuiUdpSource
from wt901.network_config import build_broadcast_ip_command, build_time_sync_command
from wt901.registers import (
    DIAGNOSTIC_READ_ADDRESSES, REG_AXOFFSET, REG_AYOFFSET, REG_AZOFFSET,
    REG_GXOFFSET, REG_GYOFFSET, REG_GZOFFSET, REG_HXOFFSET, REG_HYOFFSET,
    REG_HZOFFSET, REG_LOCALPORT, REG_MAGRANGX, REG_MAGRANGY, REG_MAGRANGZ,
    REG_SSID0, REG_UDPIP0, REG_UDPPORT, REG_WIFIMODE, decode_ascii_registers,
    format_diagnostic_registers, signed16,
)


def _pack_ascii_regs(start: int, count: int, text: str, pad: int = 0) -> dict[int, int]:
    raw = text.encode("ascii") + bytes([pad] * max(0, count * 2 - len(text)))
    raw = raw[:count * 2]
    return {start + i: raw[2 * i] | (raw[2 * i + 1] << 8) for i in range(count)}


class DeviceCommandTests(unittest.TestCase):
    def test_time_sync_command_format(self):
        dt = datetime(2026, 12, 9, 0, 5, 8, 7000)
        self.assertEqual(build_time_sync_command(dt), b"WTTIME:20261209000508007\r\n")

    def test_broadcast_ip_command_validates_unicast_ipv4(self):
        self.assertEqual(build_broadcast_ip_command(" 10.42.0.1 "), b"WIT10.42.0.1\r\n")
        for bad in ("0.0.0.0", "127.0.0.1", "255.255.255.255", "224.0.0.1", "169.254.1.2", "not-an-ip"):
            with self.assertRaises(ValueError):
                build_broadcast_ip_command(bad)

    def test_diagnostic_read_addresses_never_touch_password_region(self):
        touched = {addr + offset for addr in DIAGNOSTIC_READ_ADDRESSES for offset in range(4)}
        self.assertFalse(any(0x88 <= addr <= 0xA7 for addr in touched))

    def test_signed16_and_ascii_register_decoding(self):
        self.assertEqual(signed16(0x0064), 100)
        self.assertEqual(signed16(0xFFCE), -50)
        regs = _pack_ascii_regs(REG_SSID0, 16, "WT901-LAN", pad=0x00)
        self.assertEqual(decode_ascii_registers(regs, REG_SSID0, 16), "WT901-LAN")
        regs_ff = _pack_ascii_regs(REG_UDPIP0, 8, "10.42.0.1", pad=0xFF)
        self.assertEqual(decode_ascii_registers(regs_ff, REG_UDPIP0, 8), "10.42.0.1")
        self.assertIsNone(decode_ascii_registers({}, REG_UDPIP0, 8))

    def test_format_diagnostic_registers_renders_offsets_and_network(self):
        regs = {
            REG_AXOFFSET: 100,
            REG_AYOFFSET: 0xFFCE,  # -50 -> -5.0 LSB
            REG_AZOFFSET: 20,
            REG_GXOFFSET: 0xFFF6,  # -10 -> -1.0 LSB
            REG_GYOFFSET: 0,
            REG_GZOFFSET: 35,
            REG_HXOFFSET: 0xFFF4,  # -12
            REG_HYOFFSET: 8,
            REG_HZOFFSET: 0,
            REG_MAGRANGX: 500,
            REG_MAGRANGY: 495,
            REG_MAGRANGZ: 510,
            REG_WIFIMODE: 0x0001,
            REG_UDPPORT: 1399,
            REG_LOCALPORT: 9250,
        }
        regs.update(_pack_ascii_regs(REG_UDPIP0, 8, "10.42.0.1"))
        regs.update(_pack_ascii_regs(REG_SSID0, 16, "WT901-LAN"))
        text = format_diagnostic_registers(regs)
        self.assertIn("+10.0 / -5.0 / +2.0 LSB", text)
        self.assertIn("-1.0 / +0.0 / +3.5 LSB", text)
        self.assertIn("-12 / +8 / +0", text)
        self.assertIn("500 / 495 / 510", text)
        self.assertIn("STA 模式", text)
        self.assertIn("WT901-LAN", text)
        self.assertIn("10.42.0.1:1399", text)
        self.assertIn("9250", text)

    def test_gui_udp_sync_time_and_broadcast_ip(self):
        source = GuiUdpSource.__new__(GuiUdpSource)
        source.sock = Mock()
        source._devices = {"WT5500011590": ("10.42.0.82", time.monotonic())}
        dt = datetime(2026, 12, 9, 1, 2, 3, 456000)
        payload = source.sync_time("WT5500011590", when=dt)
        self.assertEqual(payload, b"WTTIME:20261209010203456\r\n")
        source.sock.sendto.assert_called_once_with(payload, ("10.42.0.82", 9250))

        fake_bcast = Mock()
        fake_bcast.__enter__ = Mock(return_value=fake_bcast)
        fake_bcast.__exit__ = Mock(return_value=False)
        with patch("wt901.gui_udp.socket.socket", return_value=fake_bcast):
            bpayload = source.broadcast_host_ip("10.42.0.1")
        self.assertEqual(bpayload, b"WIT10.42.0.1\r\n")
        fake_bcast.setsockopt.assert_called_once_with(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        fake_bcast.bind.assert_called_once_with(("10.42.0.1", 0))
        fake_bcast.sendto.assert_called_once_with(b"WIT10.42.0.1\r\n", ("255.255.255.255", 9250))


if __name__ == "__main__":
    unittest.main()
