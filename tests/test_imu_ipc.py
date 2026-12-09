import json
from pathlib import Path
import re
import selectors
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest

from wt901.imu_ipc import ImuPublisher, SLOTS
from wt901.protocol import AttitudePacket


DEVICES = tuple(f"WT550000000{i}" for i in range(4))


def payload(device, millis=0, *, hour=0, minute=0, second=0):
    data = bytearray(device.encode() + bytes(40) + b"\r\n")
    struct.pack_into("<BBBH", data, 15, hour, minute, second, millis)
    struct.pack_into("<hhhhh", data, 24, 2048, 16384, 0, 0, 1024)
    struct.pack_into("<h", data, 42, 16384)
    return data


class ImuIpcTests(unittest.TestCase):
    def test_units_rotation_and_clock_epochs(self):
        pub = ImuPublisher({"l_wrist": DEVICES[0]})

        def encode(millis, host_ns, **clock):
            packet = AttitudePacket.parse(payload(DEVICES[0], millis, **clock))
            line = pub.encode(host_ns, packet)
            return json.loads(line) if line is not None else None

        first = encode(990, 1_000_000_000, hour=23, minute=59, second=59)
        midnight = encode(10, 1_020_000_000)
        self.assertEqual(first["R_ref_from_sensor"][3], 1.0)
        self.assertEqual(first["acc_body_ms2"], [0, 0, 9.80665])
        self.assertAlmostEqual(first["omega_body_rads"][0], 17.45329252)
        self.assertEqual(first["mag_uT"], [100, 0, 0])
        self.assertIsNone(first["sample_mono_ns"])
        self.assertEqual(midnight["dev_ts_s"], 0.02)
        self.assertEqual(midnight["device_epoch"], first["device_epoch"])
        self.assertIsNone(encode(0, 1_030_000_000))

        later = encode(10, 2_020_000_000, second=1)
        reboot = encode(5, 2_050_000_000)
        self.assertEqual(reboot["seq"], 4)
        self.assertEqual(reboot["session_epoch"], later["session_epoch"])
        self.assertNotEqual(reboot["device_epoch"], later["device_epoch"])
        self.assertEqual(reboot["dev_ts_s"], 0)

    def test_cli_real_sockets_and_exclusive_bind(self):
        for count in (2, 4):
            with self.subTest(slots=count):
                self.check_cli(SLOTS[:count], DEVICES[:count])

    def check_cli(self, slots, devices):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "imu-v1.sock"
            cmd = [sys.executable, "-m", "wt901.imu_ipc", "--udp-port", "0",
                   "--socket", str(path)]
            record = Path(tmp) / "samples.jsonl"
            recording = len(slots) == 4
            if recording:
                cmd += ["--record", str(record)]
            for slot, device in zip(slots, devices):
                cmd += ["--slot", f"{slot}={device}"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True) as proc:
                try:
                    with selectors.DefaultSelector() as ready:
                        ready.register(proc.stdout, selectors.EVENT_READ)
                        self.assertTrue(ready.select(5), "publisher did not start")
                    banner = proc.stdout.readline()
                    self.assertRegex(banner, r"UDP \d+")
                    port = int(re.search(r"UDP (\d+)", banner)[1])
                    for replacement in ([*cmd, "--udp-port", str(port)],
                                        [*cmd, "--udp-port", "0"]):
                        occupied = subprocess.run(replacement, capture_output=True, timeout=5)
                        self.assertEqual(occupied.returncode, 1, occupied)
                    with (socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client,
                          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender):
                        client.settimeout(3)
                        first_line = b""
                        if recording:
                            sender.sendto(payload(devices[0]), ("127.0.0.1", port))
                            deadline = time.monotonic() + 3
                            while record.stat().st_size == 0 and time.monotonic() < deadline:
                                time.sleep(0.01)
                            first_line = record.read_bytes()
                            self.assertEqual(json.loads(first_line)["slot"], slots[0])
                        client.connect(str(path))
                        if recording:
                            sender.sendto(payload(devices[0]), ("127.0.0.1", port))
                        for device in ("WT5500000009", *devices):
                            sender.sendto(payload(device, millis=10), ("127.0.0.1", port))
                        with client.makefile("rb") as stream:
                            lines = [stream.readline() for _ in slots]
                        rows = [json.loads(line) for line in lines]
                        self.assertEqual([row["slot"] for row in rows], list(slots))
                        start = 2 if recording else 1
                        self.assertEqual([row["seq"] for row in rows], list(range(start, start + len(slots))))
                        self.assertTrue(all(row["schema_version"] == "wt901_imu_ipc.v1"
                                            and row["host_mono_ns"] > 0 for row in rows))
                finally:
                    proc.terminate()
                    proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)
            self.assertFalse(path.exists())
            if recording:
                expected = first_line + b"".join(lines)
                self.assertEqual(record.read_bytes(), expected)
                occupied = subprocess.run(cmd, capture_output=True, timeout=5, text=True)
                self.assertEqual(occupied.returncode, 1, occupied)
                self.assertIn(str(record), occupied.stderr)
                self.assertEqual(record.read_bytes(), expected)
                self.assertFalse(path.exists())
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rebound:
                rebound.bind(("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
