"""WT901WIFI 寄存器读写协议。

写寄存器 (HEX):
    FF AA ADDR DATAL DATAH

读寄存器:
    FF AA 27 ADDR 00   ->   应答 55 5F + 4 个寄存器(L,H) + SUM   (共 11 字节)

注意: 所有设置类寄存器必须先解锁 (写 0xB588 到 0x69), 否则写入无效。
串口数据流是持续的 54 字节数据包, 寄存器应答混在其中, 因此接收时
必须靠包头 0x55 0x5F + 校验和来甄别, 不能直接按长度切。
"""

from __future__ import annotations

import time

UNLOCK_KEY = 0xB588
UNLOCK_REG = 0x69
CMD_READ = 0x27

# 常用寄存器
REG_SAVE = 0x00
REG_CALSW = 0x01
REG_AXOFFSET = 0x05
REG_AYOFFSET = 0x06
REG_AZOFFSET = 0x07
REG_GXOFFSET = 0x08
REG_GYOFFSET = 0x09
REG_GZOFFSET = 0x0A
REG_HXOFFSET = 0x0B
REG_HYOFFSET = 0x0C
REG_HZOFFSET = 0x0D
REG_MAGRANGX = 0x1C
REG_MAGRANGY = 0x1D
REG_MAGRANGZ = 0x1E
REG_KEY = 0x69
REG_BANDWIDTH = 0x1F
REG_GYRORANGE = 0x20
REG_ACCRANGE = 0x21
REG_ORIENT = 0x23
REG_AXIS6 = 0x24
REG_FILTK = 0x25
REG_ACCFILT = 0x2A
REG_WIFIMODE = 0x2D
REG_VERSION = 0x2E
REG_UDPIP0 = 0x4C
REG_UDPPORT = 0x54
REG_LOCALPORT = 0x60
REG_RATE = 0x68
REG_SSID0 = 0x78

# 只读校准结果与网络诊断读取序列（每次返回 4 个连续寄存器；绝不读取密码区 0x88~0xA7）
DIAGNOSTIC_READ_ADDRESSES = (
    REG_AXOFFSET,  # 0x05..0x08: AX/AY/AZ/GXOFFSET
    REG_GYOFFSET,  # 0x09..0x0C: GY/GZ/HX/HYOFFSET
    REG_HZOFFSET,  # 0x0D..0x10: HZOFFSET
    REG_MAGRANGX,  # 0x1C..0x1F: MAGRANGX/Y/Z, BANDWIDTH
    REG_WIFIMODE,  # 0x2D..0x30: WIFIMODE, VERSION
    REG_UDPIP0,    # 0x4C..0x4F: UDPIP0..3
    0x50,          # 0x50..0x53: UDPIP4..7
    REG_UDPPORT,   # 0x54..0x57: UDPPORT
    REG_LOCALPORT, # 0x60..0x63: LOCALPORT
    REG_SSID0,     # 0x78..0x7B: SSID0..3
    0x7C,          # 0x7C..0x7F: SSID4..7
    0x80,          # 0x80..0x83: SSID8..11
    0x84,          # 0x84..0x87: SSID12..15
)

SAVE = 0x0000
RESTART = 0x00FF
FACTORY_RESET = 0x0001

RESPONSE_HEADER = b"\x55\x5F"
RESPONSE_LEN = 11


def _checksum_ok(frame: bytes) -> bool:
    return (sum(frame[:10]) & 0xFF) == frame[10]


def write_register(ser, addr: int, value: int) -> None:
    """写一个寄存器 (不含解锁)。value 为 16 位。"""
    ser.write(bytes([0xFF, 0xAA, addr & 0xFF,
                     value & 0xFF, (value >> 8) & 0xFF]))
    ser.flush()


def unlock(ser) -> None:
    """解锁寄存器写入权限 (约 10 秒内有效)。"""
    write_register(ser, UNLOCK_REG, UNLOCK_KEY)


def save(ser) -> None:
    """保存当前配置到设备。"""
    write_register(ser, REG_SAVE, SAVE)


def read_registers(ser, addr: int, timeout: float = 1.5) -> list[int]:
    """读 addr 起的 4 个寄存器, 返回 4 个 16 位值。

    返回: [REG1, REG2, REG3, REG4], 即 addr, addr+1, addr+2, addr+3。
    """
    ser.reset_input_buffer()
    ser.write(bytes([0xFF, 0xAA, CMD_READ, addr & 0xFF, 0x00]))
    ser.flush()

    buf = bytearray()
    deadline = time.time() + timeout
    while time.time() < deadline:
        chunk = ser.read(64)
        if chunk:
            buf.extend(chunk)
        # 在流里找带正确校验和的 55 5F 应答
        i = 0
        while True:
            i = buf.find(RESPONSE_HEADER, i)
            if i < 0:
                # 保留尾部 1 字节, 避免跨块漏掉包头
                if len(buf) > 1:
                    del buf[:-1]
                break
            if len(buf) - i >= RESPONSE_LEN:
                frame = bytes(buf[i:i + RESPONSE_LEN])
                if _checksum_ok(frame):
                    return [frame[2] | (frame[3] << 8),
                            frame[4] | (frame[5] << 8),
                            frame[6] | (frame[7] << 8),
                            frame[8] | (frame[9] << 8)]
                i += 1
            else:
                del buf[:i]
                break
    raise TimeoutError(f"读寄存器 0x{addr:02X} 超时, 未收到有效应答")


UNLOCK_SETTLE = 0.6   # 解锁后需等待约 0.6s, 否则紧接着的写入不生效


def set_rate(ser, hz: float) -> int:
    """设置回传频率 (Hz), 返回写入的寄存器值 (周期 ms)。

    寄存器值 = 1000/Hz, 单位 ms。例如 10Hz -> 100, 200Hz -> 5。
    """
    if not (0.2 <= hz <= 200):
        raise ValueError("频率需在 0.2 ~ 200 Hz 之间")
    period_ms = int(round(1000.0 / hz))
    period_ms = max(5, min(period_ms, 5000))
    unlock(ser)
    time.sleep(UNLOCK_SETTLE)
    write_register(ser, REG_RATE, period_ms)
    time.sleep(0.3)
    return period_ms


def rate_hz_from_register(value: int) -> float:
    """寄存器值 (ms) -> Hz。"""
    return 1000.0 / value if value else 0.0


def signed16(value: int) -> int:
    """将 16 位无符号寄存器值转换为有符号 int16。"""
    value &= 0xFFFF
    return value - 0x10000 if value >= 0x8000 else value


def decode_ascii_registers(registers: dict[int, int], start: int, count: int) -> str | None:
    """将连续的 16 位小端寄存器解码为可读 ASCII 字符串。

    缺少寄存器时返回 None；全 0 或全 0xFF 视为空字符串。
    """
    if any(addr not in registers for addr in range(start, start + count)):
        return None
    raw = bytearray()
    for addr in range(start, start + count):
        value = registers[addr] & 0xFFFF
        raw.append(value & 0xFF)
        raw.append((value >> 8) & 0xFF)
    # 协议字符串以 0x00 结尾，未写入的 Flash 字节可能为 0xFF
    cut = len(raw)
    for idx, byte in enumerate(raw):
        if byte in (0x00, 0xFF):
            cut = idx
            break
    text = bytes(raw[:cut]).decode("ascii", errors="replace").strip()
    return text


def format_diagnostic_registers(registers: dict[int, int]) -> str:
    """格式化只读校准零偏、磁场范围与网络配置寄存器。"""
    lines: list[str] = []

    if all(addr in registers for addr in (REG_AXOFFSET, REG_AYOFFSET, REG_AZOFFSET)):
        ax, ay, az = (signed16(registers[a]) for a in (REG_AXOFFSET, REG_AYOFFSET, REG_AZOFFSET))
        lines.append(f"加计零偏 X/Y/Z：{ax / 10:+.1f} / {ay / 10:+.1f} / {az / 10:+.1f} LSB")
    else:
        lines.append("加计零偏 X/Y/Z：未读取")

    if all(addr in registers for addr in (REG_GXOFFSET, REG_GYOFFSET, REG_GZOFFSET)):
        gx, gy, gz = (signed16(registers[a]) for a in (REG_GXOFFSET, REG_GYOFFSET, REG_GZOFFSET))
        lines.append(f"陀螺零偏 X/Y/Z：{gx / 10:+.1f} / {gy / 10:+.1f} / {gz / 10:+.1f} LSB")
    else:
        lines.append("陀螺零偏 X/Y/Z：未读取")

    if all(addr in registers for addr in (REG_HXOFFSET, REG_HYOFFSET, REG_HZOFFSET)):
        hx, hy, hz = (signed16(registers[a]) for a in (REG_HXOFFSET, REG_HYOFFSET, REG_HZOFFSET))
        lines.append(f"磁场零偏 X/Y/Z：{hx:+d} / {hy:+d} / {hz:+d}")
    else:
        lines.append("磁场零偏 X/Y/Z：未读取")

    if all(addr in registers for addr in (REG_MAGRANGX, REG_MAGRANGY, REG_MAGRANGZ)):
        mx, my, mz = (signed16(registers[a]) for a in (REG_MAGRANGX, REG_MAGRANGY, REG_MAGRANGZ))
        lines.append(f"磁场范围 X/Y/Z：{mx} / {my} / {mz}")
    else:
        lines.append("磁场范围 X/Y/Z：未读取")

    wifi_mode = registers.get(REG_WIFIMODE)
    if wifi_mode is None:
        mode_text = "未读取"
    elif (wifi_mode & 0x0F) == 0x02:
        mode_text = f"AP 模式（0x{wifi_mode:04X}）"
    else:
        mode_text = f"STA 模式（0x{wifi_mode:04X}）"

    ssid = decode_ascii_registers(registers, REG_SSID0, 16)
    udp_ip = decode_ascii_registers(registers, REG_UDPIP0, 8)
    udp_port = registers.get(REG_UDPPORT)
    local_port = registers.get(REG_LOCALPORT)

    ssid_text = "未读取" if ssid is None else (ssid or "（空）")
    udp_ip_text = "未读取" if udp_ip is None else (udp_ip or "（空）")
    udp_port_text = "未读取" if udp_port is None else str(udp_port)
    local_port_text = "未读取" if local_port is None else str(local_port)

    lines.append(f"Wi-Fi 模式：{mode_text}  ·  保存 SSID：{ssid_text}")
    lines.append(f"保存目标 UDP：{udp_ip_text}:{udp_port_text}  ·  设备本地端口：{local_port_text}")
    return "\n".join(lines)
