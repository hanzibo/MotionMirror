"""Publish live WT901 samples to local motion-capture subscribers."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import fcntl
import json
import math
import os
from pathlib import Path
import selectors
import signal
import socket
import stat
import sys
import time
from threading import Event
from uuid import uuid4

from .gui_udp import GuiUdpSource
from .protocol import AttitudePacket
from wt901_viz.orientation import rotation_matrix


SCHEMA = "wt901_imu_ipc.v1"
SLOTS = ("l_wrist", "r_wrist", "l_ankle", "r_ankle")
DAY_MS = 86_400_000
MAX_CLIENTS = 8
MAX_PENDING_BYTES = 64 * 1024


def default_socket() -> Path:
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    return runtime / "wt901" / "imu-v1.sock"


@dataclass
class DeviceClock:
    epoch: str = field(default_factory=lambda: uuid4().hex)
    last_tick_ms: int | None = None
    elapsed_ms: int = 0
    last_host_ns: int = 0

    def sample_seconds(self, packet: AttitudePacket, host_ns: int) -> float | None:
        if not (0 <= packet.hour < 24 and 0 <= packet.minute < 60
                and 0 <= packet.second < 60 and 0 <= packet.millisecond < 1000):
            return None
        tick = ((packet.hour * 60 + packet.minute) * 60 + packet.second) * 1000
        tick += packet.millisecond
        if self.last_tick_ms is not None:
            step_ms = tick - self.last_tick_ms
            host_ms = (host_ns - self.last_host_ns) / 1e6
            if self.last_tick_ms >= DAY_MS - 60_000 and tick < 60_000:
                step_ms += DAY_MS
            elif tick >= DAY_MS - 60_000 and self.last_tick_ms < 60_000:
                step_ms -= DAY_MS
            if -200 <= step_ms <= 0:
                return None  # Duplicate or slightly out of order.
            if step_ms < 0 or step_ms - host_ms > 2_000:
                self.epoch = uuid4().hex
                self.elapsed_ms = 0
            else:
                self.elapsed_ms += step_ms
        self.last_tick_ms = tick
        self.last_host_ns = host_ns
        return self.elapsed_ms / 1000


class ImuPublisher:
    def __init__(self, bindings: dict[str, str]):
        self.slots_by_device = {device: slot for slot, device in bindings.items()}
        self.clocks = {device: DeviceClock() for device in self.slots_by_device}
        self.session_epoch = uuid4().hex
        self.seq = 0

    def encode(self, host_ns: int, packet: AttitudePacket) -> bytes | None:
        device = packet.device_id
        if device not in self.slots_by_device:
            return None
        clock = self.clocks[device]
        dev_ts = clock.sample_seconds(packet, host_ns)
        if dev_ts is None:
            return None
        self.seq += 1
        row = {
            "schema_version": SCHEMA,
            "session_epoch": self.session_epoch,
            "device_epoch": clock.epoch,
            "seq": self.seq,
            "device_id": device,
            "slot": self.slots_by_device[device],
            "valid": True,
            "source": "vendor_rpy_zyx",
            "host_mono_ns": host_ns,
            "sample_mono_ns": None,
            "dev_ts_s": dev_ts,
            "R_ref_from_sensor": rotation_matrix(
                packet.roll, packet.pitch, packet.yaw).ravel().tolist(),
            "omega_body_rads": [math.radians(x) for x in
                                (packet.gyro_x, packet.gyro_y, packet.gyro_z)],
            "acc_body_ms2": [x * 9.80665 for x in (packet.acc_x, packet.acc_y, packet.acc_z)],
            "mag_uT": [packet.mag_x, packet.mag_y, packet.mag_z],
        }
        return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()


def bind_listener(stack: ExitStack, path: Path) -> socket.socket:
    """Protect a live listener and allow restart after an unclean exit."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_fd = os.open(f"{path}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stack.callback(os.close, lock_fd)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise OSError(f"已有 WT901 发布端使用 {path}") from exc
    try:
        info = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise OSError(f"无法使用 socket 路径 {path}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise OSError(f"已有进程监听 {path}")
    listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    listener.bind(str(path))
    stack.callback(path.unlink, missing_ok=True)
    path.chmod(0o600)
    listener.listen(MAX_CLIENTS)
    listener.setblocking(False)
    return listener


def serve(bindings: dict[str, str], path: Path, udp_port: int,
          stop: Event, record_path: Path | None = None) -> None:
    publisher = ImuPublisher(bindings)
    with ExitStack() as stack:
        source = GuiUdpSource(port=udp_port)
        stack.callback(source.close)
        listener = bind_listener(stack, path)
        record = stack.enter_context(record_path.open("xb", buffering=64 * 1024)) if record_path else None
        selector = stack.enter_context(selectors.DefaultSelector())
        selector.register(listener, selectors.EVENT_READ)
        selector.register(source.sock, selectors.EVENT_READ)
        clients: dict[socket.socket, bytearray] = {}

        def disconnect(client: socket.socket) -> None:
            selector.unregister(client)
            del clients[client]
            client.close()

        def disconnect_all() -> None:
            for client in tuple(clients):
                disconnect(client)

        stack.callback(disconnect_all)
        print(f"WT901 IMU IPC · UDP {source.sock.getsockname()[1]} · {path}", flush=True)
        if record is not None:
            print(f"IMU JSONL · {record_path}", flush=True)
        flush_at = time.monotonic() + 0.25
        while not stop.is_set():
            for key, events in selector.select(timeout=0.25):
                sock = key.fileobj
                if sock is listener:
                    client, _ = listener.accept()
                    if len(clients) >= MAX_CLIENTS:
                        client.close()
                    else:
                        client.setblocking(False)
                        client.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, MAX_PENDING_BYTES)
                        clients[client] = bytearray()
                        selector.register(client, selectors.EVENT_READ)
                elif sock is source.sock:
                    packets = source.poll_timed()
                    source.take_replies()
                    for host_ns, packet in packets:
                        line = publisher.encode(host_ns, packet)
                        if line is None:
                            continue
                        if record is not None:
                            record.write(line)
                        for client, pending in tuple(clients.items()):
                            if len(pending) + len(line) > MAX_PENDING_BYTES:
                                disconnect(client)
                            else:
                                if not pending:
                                    selector.modify(client, selectors.EVENT_READ | selectors.EVENT_WRITE)
                                pending.extend(line)
                elif sock in clients:
                    pending = clients[sock]
                    try:
                        if events & selectors.EVENT_READ:
                            sock.recv(1)  # EOF or unsolicited subscriber input.
                            disconnect(sock)
                        elif events & selectors.EVENT_WRITE:
                            del pending[:sock.send(pending)]
                            if not pending:
                                selector.modify(sock, selectors.EVENT_READ)
                    except BlockingIOError:
                        continue
                    except OSError:
                        disconnect(sock)
            if record is not None and time.monotonic() >= flush_at:
                record.flush()
                flush_at = time.monotonic() + 0.25


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", action="append", required=True, metavar="SLOT=DEVICE_ID")
    parser.add_argument("--socket", type=Path, default=default_socket())
    parser.add_argument("--udp-port", type=int, default=1399)
    parser.add_argument("--record", type=Path, metavar="NEW.jsonl",
                        help="保存全部已发布的样本，文件必须不存在")
    args = parser.parse_args(argv)
    bindings = {}
    for binding in args.slot:
        slot, sep, device = binding.partition("=")
        if not sep or slot not in SLOTS or len(device) != 12 or not device.startswith("WT"):
            parser.error(f"无效绑定 {binding!r}，请使用 SLOT=DEVICE_ID，槽位为 {', '.join(SLOTS)}")
        if slot in bindings or device in bindings.values():
            parser.error(f"重复的槽位或设备 ID {binding!r}")
        bindings[slot] = device
    if not 0 <= args.udp_port <= 65535:
        parser.error("--udp-port 必须在 0 到 65535 之间")

    stop = Event()

    def request_stop(signum, frame):
        stop.set()

    previous_handlers = {sig: signal.signal(sig, request_stop)
                         for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        serve(bindings, args.socket.expanduser(), args.udp_port, stop,
              args.record.expanduser() if args.record is not None else None)
    except OSError as exc:
        print(f"WT901 IMU IPC 启动/采集/录制失败: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
