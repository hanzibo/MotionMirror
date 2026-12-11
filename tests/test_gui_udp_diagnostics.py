import socket
import struct
import unittest
from unittest.mock import patch
from wt901.gui_udp import GuiUdpSource
from wt901.registers import REG_ACCRANGE, REG_BANDWIDTH, REG_CALSW


def attitude(device, *, acc_raw, gyro_raw):
    return (device.encode() + bytes(8) + struct.pack("<6h", 0, 0, acc_raw, gyro_raw, 0, 0)
            + bytes(20) + b"\r\n")


def register_reply(*values):
    payload = b"\x55\x5f" + struct.pack("<4H", *values)
    return payload + bytes((sum(payload) & 0xff,))


class UdpRangeTests(unittest.TestCase):
    def test_per_device_ranges_and_verified_range_switch(self):
        narrow, wide = "WT5500011408", "WT5500011381"
        with GuiUdpSource(0, "127.0.0.1", detect_ranges=True) as source, \
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as first, \
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as second, \
                patch.object(source, "_send") as send:
            first.bind(("127.0.0.2", 0))
            second.bind(("127.0.0.3", 0))
            destination = source.sock.getsockname()
            first_sample = attitude(narrow, acc_raw=16384, gyro_raw=8192)
            second_sample = attitude(wide, acc_raw=2048, gyro_raw=8192)
            first.sendto(first_sample, destination)
            second.sendto(second_sample, destination)
            self.assertEqual(source.poll(), [])
            self.assertEqual([call.args[1][3] for call in send.call_args_list],
                             [REG_BANDWIDTH, REG_BANDWIDTH])

            # Addressless replies from auto discovery must not satisfy a UI read.
            source.read_registers(narrow, REG_CALSW)
            first.sendto(register_reply(3, 0, 0, 0), destination)
            second.sendto(register_reply(3, 3, 3, 0), destination)
            source.poll()
            self.assertEqual(source.take_replies(), [])
            self.assertEqual(send.call_args.args[1][3], REG_CALSW)
            first.sendto(register_reply(7, 0, 0, 0), destination)
            first.sendto(first_sample, destination)
            second.sendto(second_sample, destination)
            packets = {packet.device_id: packet for packet in source.poll()}
            self.assertEqual(source.take_replies(), [(narrow, (7, 0, 0, 0))])
            self.assertEqual((packets[narrow].acc_z, packets[narrow].gyro_x), (1., 62.5))
            self.assertEqual((packets[wide].acc_z, packets[wide].gyro_x), (1., 500.))

            source.write_register(narrow, REG_ACCRANGE, 1)
            self.assertIsNone(source.latest_packet(narrow))
            first.sendto(attitude(narrow, acc_raw=8192, gyro_raw=8192), destination)
            self.assertEqual(source.poll(), [])
            source.read_registers(narrow, REG_ACCRANGE)
            first.sendto(register_reply(1, 0, 0, 0), destination)
            first.sendto(attitude(narrow, acc_raw=8192, gyro_raw=8192), destination)
            packet, = source.poll()
            self.assertEqual((packet.acc_z, packet.gyro_x), (1., 62.5))


class UdpDiagnosticsTests(unittest.TestCase):
    def test_logging_does_not_change_parser_and_records_gaps(self):
        source=GuiUdpSource(port=0,host='127.0.0.1')
        sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        raw=b'WT5500011381'+bytes(40)+b'\r\n'
        try:
            sender.sendto(raw,source.sock.getsockname())
            self.assertEqual(len(source.poll_timed()),1)
            self.assertEqual(source.take_diagnostics(),[])
            source.enable_diagnostics(True)
            for _ in range(2):
                sender.sendto(b'bad'+raw,source.sock.getsockname())
                self.assertEqual(len(source.poll_timed()),1)
            rows=source.take_diagnostics()
            parsed=[r for r in rows if r['event']=='imu_parsed']
            self.assertEqual(len(parsed),2)
            self.assertIsNone(parsed[0]['gap_ms'])
            self.assertGreaterEqual(parsed[1]['gap_ms'],0)
            self.assertTrue(all(r['discarded_bytes']==3 for r in rows if r['event']=='udp_parse'))
            self.assertEqual(len([r for r in rows if r['event']=='udp_datagram']),2)
            self.assertEqual(source.take_diagnostics(),[])
        finally:
            sender.close();source.close()

    def test_bounded_buffer_reports_loss(self):
        source=GuiUdpSource(port=0,host='127.0.0.1')
        try:
            source.enable_diagnostics(True)
            for i in range(20005):source.diagnostic_event('test',value=i)
            rows=source.take_diagnostics()
            self.assertEqual(len(rows),20001)
            self.assertEqual(rows[-1]['dropped'],5)
            source.enable_diagnostics(False)
            self.assertEqual(source.take_diagnostics(),[])
        finally:source.close()


if __name__=='__main__':unittest.main()
