"""SmartWear IMU, UTC, and configuration packets carried over receiver UART."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import statistics
import struct


UART_MAGIC = b"UB"
UART_VERSION = 1
UART_TYPE_TQ_REQUEST = 1
UART_TYPE_TR_RESPONSE = 2
UART_TYPE_RAW_IMU = 3
UART_TYPE_NT_REPORT = 4
UART_TYPE_NRF_CLOCK_REQUEST = 5
UART_TYPE_NRF_CLOCK_RESPONSE = 6
UART_TYPE_CONFIG_COMMAND = 7
UART_TYPE_SCAN_RESULT = 8
UART_TYPE_CONFIG_STATUS = 9
UART_MESSAGE_TYPES = (
    UART_TYPE_TQ_REQUEST,
    UART_TYPE_TR_RESPONSE,
    UART_TYPE_RAW_IMU,
    UART_TYPE_NT_REPORT,
    UART_TYPE_NRF_CLOCK_REQUEST,
    UART_TYPE_NRF_CLOCK_RESPONSE,
    UART_TYPE_CONFIG_COMMAND,
    UART_TYPE_SCAN_RESULT,
    UART_TYPE_CONFIG_STATUS,
)
DEVICE_COUNT = 2

BLE_TIME_VERSION = 2
BLE_TIME_FLAG_UTC_VALID = 0x01
BLE_TIME_KNOWN_FLAGS = BLE_TIME_FLAG_UTC_VALID
NRF_CLOCK_VERSION = 1
NT_REPORT_VERSION = 1
UART_CONFIG_VERSION = 1
UART_CMD_SCAN_START = 1
UART_CMD_SCAN_STOP = 2
UART_CMD_ASSIGN = 3
UART_CMD_CLEAR = 4
UART_CMD_STATUS = 5
UART_CMD_RADIO_SUSPEND = 6
UART_CMD_RADIO_RESUME = 7

BLE_TIME_PACKET_SIZE = 32
UART_TIME_PACKET_SIZE = 42
RAW_IMU_FRAME_SIZE = 136
UART_RAW_IMU_PACKET_SIZE = 8 + RAW_IMU_FRAME_SIZE + 2
UART_MAX_PAYLOAD_SIZE = RAW_IMU_FRAME_SIZE
MAX_VALID_RTT_NS = 100_000_000
DEFAULT_RTT_FILTER_ALPHA = 0.25
DEFAULT_RTT_FILTER_WINDOW = 9

_UART_HEADER = struct.Struct("<2sBBBBH")
_UART_CRC = struct.Struct("<H")
_TQ = struct.Struct("<2sBBIQQQ")
_TR = struct.Struct("<2sBBIQQq")
_NT = struct.Struct("<2sBBIQqQ")
_LINK_STATUS = struct.Struct("<2sBBbbBBBBI18x")

class ProtocolError(ValueError):
    """The supplied bytes do not form a valid UART/BLE time packet."""


@dataclass(frozen=True)
class UartConfigCommand:
    command: int
    request_id: int
    slot: int = 0
    address_type: int = 0
    address: bytes = b"\0" * 6

    def pack(self) -> bytes:
        if self.command not in range(UART_CMD_SCAN_START, UART_CMD_RADIO_RESUME + 1):
            raise ProtocolError("invalid UART configuration command")
        if not 0 < self.request_id < 1 << 32:
            raise ProtocolError("configuration request id must be nonzero uint32")
        payload = bytearray(BLE_TIME_PACKET_SIZE)
        payload[:4] = b"CQ" + bytes((UART_CONFIG_VERSION, self.command))
        struct.pack_into("<I", payload, 4, self.request_id)
        if self.command == UART_CMD_ASSIGN:
            if self.slot not in (0, 1) or self.address_type not in (0, 1):
                raise ProtocolError("invalid role slot or BLE address type")
            if len(self.address) != 6 or not any(self.address):
                raise ProtocolError("BLE address must contain six bytes")
            payload[8] = self.slot
            payload[9] = self.address_type
            payload[10:16] = self.address
        return bytes(payload)

    @classmethod
    def unpack(cls, payload: bytes) -> "UartConfigCommand":
        if len(payload) != BLE_TIME_PACKET_SIZE or payload[:2] != b"CQ":
            raise ProtocolError("invalid UART configuration command payload")
        if payload[2] != UART_CONFIG_VERSION:
            raise ProtocolError("unsupported UART configuration version")
        result = cls(payload[3], struct.unpack_from("<I", payload, 4)[0],
                     payload[8], payload[9], bytes(payload[10:16]))
        if result.pack() != payload:
            raise ProtocolError("UART configuration command has nonzero reserved bytes")
        return result


@dataclass(frozen=True)
class UartScanResult:
    request_id: int
    address_type: int
    rssi: int
    address: bytes
    name: str

    @classmethod
    def unpack(cls, payload: bytes) -> "UartScanResult":
        if (len(payload) != BLE_TIME_PACKET_SIZE or payload[:2] != b"SR" or
                payload[2] != UART_CONFIG_VERSION):
            raise ProtocolError("invalid UART scan result")
        if payload[3] != 0 or payload[8] not in (0, 1) or payload[16] > 15:
            raise ProtocolError("invalid UART scan result fields")
        name_len = payload[16]
        if any(payload[17 + name_len:]):
            raise ProtocolError("UART scan result has nonzero reserved bytes")
        try:
            name = bytes(payload[17:17 + name_len]).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ProtocolError("scan result name is not UTF-8") from error
        return cls(struct.unpack_from("<I", payload, 4)[0], payload[8],
                   struct.unpack_from("<b", payload, 9)[0],
                   bytes(payload[10:16]), name)

    @property
    def address_text(self) -> str:
        return ":".join(f"{value:02X}" for value in self.address)


@dataclass(frozen=True)
class UartConfigStatus:
    request_id: int
    command: int
    result: int
    assigned_mask: int
    connected_mask: int
    notify_mask: int
    live_mask: int
    radio_suspended: bool
    upper_address: bytes
    upper_type: int
    lower_address: bytes
    lower_type: int
    candidate_count: int
    scanning: bool

    @classmethod
    def unpack(cls, payload: bytes) -> "UartConfigStatus":
        if (len(payload) != BLE_TIME_PACKET_SIZE or payload[:2] != b"CS" or
                payload[2:4] != bytes((UART_CONFIG_VERSION, 1))):
            raise ProtocolError("invalid UART configuration status")
        if (payload[10] & ~3 or payload[11] & ~3 or payload[12] & ~3 or
                payload[13] & ~3 or payload[14] not in (0, 1) or payload[15]):
            raise ProtocolError("invalid role mask in UART configuration status")
        if payload[22] not in (0, 1) or payload[29] not in (0, 1) or payload[31] not in (0, 1):
            raise ProtocolError("invalid UART configuration status fields")
        return cls(
            struct.unpack_from("<I", payload, 4)[0], payload[8], payload[9],
            payload[10], payload[11], payload[12], payload[13], bool(payload[14]),
            bytes(payload[16:22]), payload[22], bytes(payload[23:29]),
            payload[29], payload[30], bool(payload[31]),
        )


@dataclass(frozen=True)
class ReceiverLinkStatus:
    rssi_valid_mask: int
    rssi: tuple[int, int]
    connected_mask: int
    notify_mask: int
    live_mask: int
    radio_suspended: bool
    sampled_uptime_ms: int

    def pack(self) -> bytes:
        masks = (self.rssi_valid_mask, self.connected_mask,
                 self.notify_mask, self.live_mask)
        if any(mask & ~3 for mask in masks):
            raise ProtocolError("invalid receiver link status mask")
        if any(not -127 < value < 20 for index, value in enumerate(self.rssi)
               if self.rssi_valid_mask & (1 << index)):
            raise ProtocolError("invalid receiver link status RSSI")
        return _LINK_STATUS.pack(
            b"RS", 1, self.rssi_valid_mask, *self.rssi,
            self.connected_mask, self.notify_mask, self.live_mask,
            int(self.radio_suspended), self.sampled_uptime_ms,
        )

    @classmethod
    def unpack(cls, payload: bytes):
        if len(payload) != BLE_TIME_PACKET_SIZE:
            raise ProtocolError("invalid receiver link status size")
        magic, version, valid, rssi0, rssi1, connected, notify, live, suspended, uptime = \
            _LINK_STATUS.unpack(payload)
        if magic != b"RS" or version != 1 or suspended not in (0, 1):
            raise ProtocolError("invalid receiver link status header")
        result = cls(valid, (rssi0, rssi1), connected, notify, live,
                     bool(suspended), uptime)
        if result.pack() != payload:
            raise ProtocolError("invalid receiver link status fields")
        return result


class SmoothedRttFilter:
    """FGP-compatible per-device median/MAD limiter followed by RTT EWMA."""

    def __init__(
        self,
        alpha: float = DEFAULT_RTT_FILTER_ALPHA,
        window_size: int = DEFAULT_RTT_FILTER_WINDOW,
        max_rtt_ns: int = MAX_VALID_RTT_NS,
    ) -> None:
        if not 0 < alpha <= 1 or window_size < 3:
            raise ValueError("invalid RTT filter configuration")
        self.alpha = alpha
        self.max_rtt_ns = max_rtt_ns
        self.samples: deque[int] = deque(maxlen=window_size)
        self.value_ns: float | None = None

    def update(self, sample_ns: int) -> int:
        if sample_ns <= 0 or sample_ns > self.max_rtt_ns:
            return self.current_ns
        candidate = sample_ns
        if len(self.samples) >= 3:
            median = int(statistics.median(self.samples))
            mad = int(statistics.median(abs(value - median) for value in self.samples))
            tolerance = max(2_000_000, 3 * mad)
            candidate = min(max(candidate, median - tolerance), median + tolerance)
        self.samples.append(sample_ns)
        if self.value_ns is None:
            self.value_ns = float(candidate)
        else:
            self.value_ns += self.alpha * (candidate - self.value_ns)
        return self.current_ns

    @property
    def current_ns(self) -> int:
        return int(round(self.value_ns)) if self.value_ns is not None else 0


def crc16_ccitt_false(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xffff, no reflection/xorout."""

    crc = 0xFFFF
    for value in data:
        crc ^= value << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class TimeRequestV2:
    flags: int
    sequence: int
    client_tick_ns: int
    client_utc_ns: int
    previous_round_trip_ns: int

    @classmethod
    def unpack(cls, payload: bytes) -> "TimeRequestV2":
        if len(payload) != _TQ.size:
            raise ProtocolError(f"TQ must be exactly {_TQ.size} bytes")
        magic, version, flags, sequence, tick, utc_ns, previous_rtt = _TQ.unpack(payload)
        if magic != b"TQ" or version != BLE_TIME_VERSION:
            raise ProtocolError("invalid TQ magic or version")
        if flags & ~BLE_TIME_KNOWN_FLAGS:
            raise ProtocolError(f"unknown TQ flags: 0x{flags:02x}")
        if sequence == 0:
            raise ProtocolError("TQ sequence 0 is reserved")
        if bool(flags & BLE_TIME_FLAG_UTC_VALID) != (utc_ns != 0):
            raise ProtocolError("TQ UTC flag and client UTC are inconsistent")
        return cls(flags, sequence, tick, utc_ns, previous_rtt)

    def pack(self) -> bytes:
        if self.flags & ~BLE_TIME_KNOWN_FLAGS:
            raise ProtocolError(f"unknown TQ flags: 0x{self.flags:02x}")
        if self.sequence == 0:
            raise ProtocolError("TQ sequence 0 is reserved")
        if bool(self.flags & BLE_TIME_FLAG_UTC_VALID) != (self.client_utc_ns != 0):
            raise ProtocolError("TQ UTC flag and client UTC are inconsistent")
        return _TQ.pack(
            b"TQ",
            BLE_TIME_VERSION,
            self.flags,
            self.sequence,
            self.client_tick_ns,
            self.client_utc_ns,
            self.previous_round_trip_ns,
        )


@dataclass(frozen=True)
class TimeResponseV2:
    flags: int
    sequence: int
    host_receive_utc_ns: int
    host_send_utc_ns: int
    correction_ns: int

    @classmethod
    def unpack(cls, payload: bytes) -> "TimeResponseV2":
        if len(payload) != _TR.size:
            raise ProtocolError(f"TR must be exactly {_TR.size} bytes")
        magic, version, flags, sequence, receive_ns, send_ns, correction_ns = _TR.unpack(payload)
        if magic != b"TR" or version != BLE_TIME_VERSION:
            raise ProtocolError("invalid TR magic or version")
        if flags & ~BLE_TIME_KNOWN_FLAGS:
            raise ProtocolError(f"unknown TR flags: 0x{flags:02x}")
        if sequence == 0:
            raise ProtocolError("TR sequence 0 is reserved")
        if receive_ns > send_ns or send_ns >= 1 << 63:
            raise ProtocolError("invalid TR T2/T3 timestamps")
        if not flags & BLE_TIME_FLAG_UTC_VALID and correction_ns != 0:
            raise ProtocolError("TR correction must be zero when its flag is clear")
        return cls(flags, sequence, receive_ns, send_ns, correction_ns)

    def pack(self) -> bytes:
        if self.flags & ~BLE_TIME_KNOWN_FLAGS:
            raise ProtocolError(f"unknown TR flags: 0x{self.flags:02x}")
        if self.sequence == 0:
            raise ProtocolError("TR sequence 0 is reserved")
        if self.host_receive_utc_ns > self.host_send_utc_ns or self.host_send_utc_ns >= 1 << 63:
            raise ProtocolError("invalid TR T2/T3 timestamps")
        if not self.flags & BLE_TIME_FLAG_UTC_VALID and self.correction_ns != 0:
            raise ProtocolError("TR correction must be zero when its flag is clear")
        return _TR.pack(
            b"TR",
            BLE_TIME_VERSION,
            self.flags,
            self.sequence,
            self.host_receive_utc_ns,
            self.host_send_utc_ns,
            self.correction_ns,
        )


def make_time_response(
    request: TimeRequestV2,
    host_receive_utc_ns: int,
    host_send_utc_ns: int,
    rtt_filter: SmoothedRttFilter,
) -> TimeResponseV2:
    """Build the FGP-compatible TR; the caller must capture T2/T3 at I/O edges."""

    filtered_rtt_ns = rtt_filter.update(request.previous_round_trip_ns)
    if request.flags & BLE_TIME_FLAG_UTC_VALID:
        correction_ns = (
            host_receive_utc_ns - filtered_rtt_ns // 2 - request.client_utc_ns
        )
        if not -(1 << 63) <= correction_ns < (1 << 63):
            raise ProtocolError("TR correction does not fit int64")
        flags = BLE_TIME_FLAG_UTC_VALID
    else:
        correction_ns = 0
        flags = 0
    return TimeResponseV2(
        flags,
        request.sequence,
        host_receive_utc_ns,
        host_send_utc_ns,
        correction_ns,
    )


@dataclass(frozen=True)
class NrfClockRequestV1:
    flags: int
    sequence: int
    local_tick_ns: int
    client_utc_ns: int
    previous_round_trip_ns: int

    @classmethod
    def unpack(cls, payload: bytes) -> "NrfClockRequestV1":
        if len(payload) != _TQ.size:
            raise ProtocolError(f"UQ must be exactly {_TQ.size} bytes")
        magic, version, flags, sequence, tick, utc_ns, previous_rtt = _TQ.unpack(payload)
        if magic != b"UQ" or version != NRF_CLOCK_VERSION:
            raise ProtocolError("invalid UQ magic or version")
        if flags & ~BLE_TIME_KNOWN_FLAGS or sequence == 0 or tick == 0:
            raise ProtocolError("invalid UQ flags, sequence, or local tick")
        if bool(flags & BLE_TIME_FLAG_UTC_VALID) != (utc_ns != 0):
            raise ProtocolError("UQ UTC flag and client UTC are inconsistent")
        return cls(flags, sequence, tick, utc_ns, previous_rtt)

    def pack(self) -> bytes:
        if self.flags & ~BLE_TIME_KNOWN_FLAGS or self.sequence == 0 or self.local_tick_ns == 0:
            raise ProtocolError("invalid UQ flags, sequence, or local tick")
        if bool(self.flags & BLE_TIME_FLAG_UTC_VALID) != (self.client_utc_ns != 0):
            raise ProtocolError("UQ UTC flag and client UTC are inconsistent")
        return _TQ.pack(
            b"UQ", NRF_CLOCK_VERSION, self.flags, self.sequence,
            self.local_tick_ns, self.client_utc_ns, self.previous_round_trip_ns,
        )


@dataclass(frozen=True)
class NrfClockResponseV1:
    flags: int
    sequence: int
    host_receive_utc_ns: int
    host_send_utc_ns: int
    correction_ns: int

    @classmethod
    def unpack(cls, payload: bytes) -> "NrfClockResponseV1":
        if len(payload) != _TR.size:
            raise ProtocolError(f"UR must be exactly {_TR.size} bytes")
        magic, version, flags, sequence, receive_ns, send_ns, correction_ns = _TR.unpack(payload)
        if magic != b"UR" or version != NRF_CLOCK_VERSION:
            raise ProtocolError("invalid UR magic or version")
        if flags & ~BLE_TIME_KNOWN_FLAGS or sequence == 0:
            raise ProtocolError("invalid UR flags or sequence")
        if receive_ns == 0 or receive_ns > send_ns or send_ns >= 1 << 63:
            raise ProtocolError("invalid UR T2/T3 timestamps")
        if not flags & BLE_TIME_FLAG_UTC_VALID and correction_ns != 0:
            raise ProtocolError("UR correction must be zero when its flag is clear")
        return cls(flags, sequence, receive_ns, send_ns, correction_ns)

    def pack(self) -> bytes:
        if self.flags & ~BLE_TIME_KNOWN_FLAGS or self.sequence == 0:
            raise ProtocolError("invalid UR flags or sequence")
        if (self.host_receive_utc_ns == 0 or
                self.host_receive_utc_ns > self.host_send_utc_ns or
                self.host_send_utc_ns >= 1 << 63):
            raise ProtocolError("invalid UR T2/T3 timestamps")
        if not self.flags & BLE_TIME_FLAG_UTC_VALID and self.correction_ns != 0:
            raise ProtocolError("UR correction must be zero when its flag is clear")
        return _TR.pack(
            b"UR", NRF_CLOCK_VERSION, self.flags, self.sequence,
            self.host_receive_utc_ns, self.host_send_utc_ns, self.correction_ns,
        )


def make_nrf_clock_response(
    request: NrfClockRequestV1,
    host_receive_utc_ns: int,
    host_send_utc_ns: int,
    rtt_filter: SmoothedRttFilter,
) -> NrfClockResponseV1:
    """Build the receiver-clock UR response from host UTC edge timestamps."""

    filtered_rtt_ns = rtt_filter.update(request.previous_round_trip_ns)
    if request.flags & BLE_TIME_FLAG_UTC_VALID:
        correction_ns = (
            host_receive_utc_ns - filtered_rtt_ns // 2 - request.client_utc_ns
        )
        if not -(1 << 63) <= correction_ns < (1 << 63):
            raise ProtocolError("UR correction does not fit int64")
        flags = BLE_TIME_FLAG_UTC_VALID
    else:
        correction_ns = 0
        flags = 0
    return NrfClockResponseV1(
        flags, request.sequence, host_receive_utc_ns, host_send_utc_ns,
        correction_ns,
    )


@dataclass(frozen=True)
class SyncReportV1:
    flags: int
    sequence: int
    device_utc_ns: int
    offset_ns: int
    round_trip_ns: int

    @classmethod
    def unpack(cls, payload: bytes) -> "SyncReportV1":
        if len(payload) != _NT.size:
            raise ProtocolError(f"NT must be exactly {_NT.size} bytes")
        magic, version, flags, sequence, utc_ns, offset_ns, rtt_ns = _NT.unpack(payload)
        if magic != b"NT" or version != NT_REPORT_VERSION or flags & ~BLE_TIME_KNOWN_FLAGS:
            raise ProtocolError("invalid NT magic, version, or flags")
        if flags & BLE_TIME_FLAG_UTC_VALID:
            if sequence == 0 or utc_ns == 0 or rtt_ns > MAX_VALID_RTT_NS:
                raise ProtocolError("invalid synchronized NT report")
        elif any((sequence, utc_ns, offset_ns, rtt_ns)):
            raise ProtocolError("unsynchronized NT report must contain zero state")
        return cls(flags, sequence, utc_ns, offset_ns, rtt_ns)


@dataclass(frozen=True)
class UartTimePacket:
    message_type: int
    device: int
    payload: bytes

    def pack(self) -> bytes:
        if self.message_type not in UART_MESSAGE_TYPES:
            raise ProtocolError(f"unknown UART message type: {self.message_type}")
        if not 0 <= self.device < DEVICE_COUNT:
            raise ProtocolError(f"invalid device slot: {self.device}")
        expected_length = (
            RAW_IMU_FRAME_SIZE
            if self.message_type == UART_TYPE_RAW_IMU
            else BLE_TIME_PACKET_SIZE
        )
        if len(self.payload) != expected_length:
            raise ProtocolError(f"payload must be exactly {expected_length} bytes")

        body = _UART_HEADER.pack(
            UART_MAGIC,
            UART_VERSION,
            self.message_type,
            self.device,
            0,
            expected_length,
        ) + self.payload
        return body + _UART_CRC.pack(crc16_ccitt_false(body))

    @classmethod
    def unpack(cls, frame: bytes) -> "UartTimePacket":
        if len(frame) < _UART_HEADER.size + _UART_CRC.size:
            raise ProtocolError("UART frame is shorter than its header and CRC")
        magic, version, message_type, device, reserved, payload_length = _UART_HEADER.unpack_from(frame)
        if magic != UART_MAGIC or version != UART_VERSION:
            raise ProtocolError("invalid UART magic or version")
        if message_type not in UART_MESSAGE_TYPES:
            raise ProtocolError(f"unknown UART message type: {message_type}")
        if not 0 <= device < DEVICE_COUNT or reserved != 0:
            raise ProtocolError("invalid UART device or reserved field")
        expected_length = (
            RAW_IMU_FRAME_SIZE
            if message_type == UART_TYPE_RAW_IMU
            else BLE_TIME_PACKET_SIZE
        )
        if payload_length != expected_length:
            raise ProtocolError(f"invalid UART payload length: {payload_length}")
        expected_frame_size = _UART_HEADER.size + payload_length + _UART_CRC.size
        if len(frame) != expected_frame_size:
            raise ProtocolError(f"invalid UART frame size: {len(frame)}")
        expected_crc = _UART_CRC.unpack_from(frame, len(frame) - _UART_CRC.size)[0]
        actual_crc = crc16_ccitt_false(frame[:-_UART_CRC.size])
        if actual_crc != expected_crc:
            raise ProtocolError(
                f"UART CRC mismatch: expected 0x{expected_crc:04x}, calculated 0x{actual_crc:04x}"
            )
        payload = frame[_UART_HEADER.size : _UART_HEADER.size + payload_length]
        if message_type == UART_TYPE_TQ_REQUEST:
            TimeRequestV2.unpack(payload)
        elif message_type == UART_TYPE_TR_RESPONSE:
            TimeResponseV2.unpack(payload)
        elif message_type == UART_TYPE_RAW_IMU:
            validate_raw_imu_frame(payload)
        elif message_type == UART_TYPE_NT_REPORT:
            SyncReportV1.unpack(payload)
        elif message_type == UART_TYPE_NRF_CLOCK_REQUEST:
            NrfClockRequestV1.unpack(payload)
        elif message_type == UART_TYPE_NRF_CLOCK_RESPONSE:
            NrfClockResponseV1.unpack(payload)
        elif message_type == UART_TYPE_CONFIG_COMMAND:
            UartConfigCommand.unpack(payload)
        elif message_type == UART_TYPE_SCAN_RESULT:
            UartScanResult.unpack(payload)
        else:
            if payload[:2] == b"CS":
                UartConfigStatus.unpack(payload)
            elif payload[:2] == b"RS":
                ReceiverLinkStatus.unpack(payload)
            else:
                raise ProtocolError("unknown UART type 9 status payload")
        return cls(message_type, device, payload)


def validate_raw_imu_frame(frame: bytes) -> None:
    """Validate the 136-byte SmartWear update-sequence BLE notification payload."""

    if len(frame) != RAW_IMU_FRAME_SIZE:
        raise ProtocolError(f"raw IMU frame must be {RAW_IMU_FRAME_SIZE} bytes")
    if frame[:2] != b"\xff\xfe":
        raise ProtocolError("invalid raw IMU header")
    if frame[124:126] != b"UT" or frame[126] & ~0x01:
        raise ProtocolError("invalid raw IMU UT extension")
    frame_utc_ns = struct.unpack_from("<Q", frame, 127)[0]
    if bool(frame[126] & 0x01) != (frame_utc_ns != 0):
        raise ProtocolError("raw IMU UTC flag and value are inconsistent")
    if (sum(frame[:135]) & 0xFF) != frame[135]:
        raise ProtocolError("invalid raw IMU checksum")


def decode_raw_imu_frame(frame: bytes) -> dict:
    """Decode the current single-update-sequence format, after strict validation."""
    validate_raw_imu_frame(frame)
    imus = []
    for i in range(6):
        count, sample_time, ax, ay, az, qx, qy, qz, qw = struct.unpack_from(
            "<HI3h4h", frame, 4 + i * 20)
        imus.append({
            "packetCnt": count, "sampleTimeFine": sample_time,
            "acceleration": [v / 256.0 for v in (ax, ay, az)],
            "quaternionXYZW": [v / 16384.0 for v in (qx, qy, qz, qw)],
        })
    return {"updateSequence": struct.unpack_from("<H", frame, 2)[0],
            "utcValid": bool(frame[126] & 1),
            "frameUtcNs": struct.unpack_from("<Q", frame, 127)[0],
            "imus": imus}


class UpdateSequenceTracker:
    """Independent device baselines. Reset on a known garment reboot/reconnect.

    Missing updates include pending overwrite and downstream loss; they are not
    an RF loss count. A reboot or full 65536-step wrap cannot be inferred here.
    """
    def __init__(self):
        self.previous = {}

    def reset(self, device):
        self.previous.pop(device, None)

    def observe(self, device, sequence, receive_ns):
        previous = self.previous.get(device)
        self.previous[device] = (sequence, receive_ns)
        if previous is None:
            return {"updateDelta": None, "unobservedUpdates": None,
                    "receiveGapMs": None}
        delta = (sequence - previous[0]) & 0xffff
        return {"updateDelta": delta,
                "unobservedUpdates": delta - 1 if delta else None,
                "receiveGapMs": (receive_ns - previous[1]) / 1e6}


class StreamDecoder:
    """Recover time and raw-IMU packets from a mixed/noisy UART byte stream."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[UartTimePacket]:
        self._buffer.extend(data)
        packets: list[UartTimePacket] = []
        while True:
            start = self._buffer.find(UART_MAGIC)
            if start < 0:
                if self._buffer[-1:] != UART_MAGIC[:1]:
                    self._buffer.clear()
                else:
                    del self._buffer[:-1]
                break
            if start:
                del self._buffer[:start]
            if len(self._buffer) < _UART_HEADER.size:
                break
            payload_length = struct.unpack_from("<H", self._buffer, 6)[0]
            if payload_length > UART_MAX_PAYLOAD_SIZE:
                del self._buffer[0]
                continue
            frame_size = _UART_HEADER.size + payload_length + _UART_CRC.size
            if len(self._buffer) < frame_size:
                break
            candidate = bytes(self._buffer[:frame_size])
            try:
                packet = UartTimePacket.unpack(candidate)
            except ProtocolError:
                del self._buffer[0]
                continue
            packets.append(packet)
            del self._buffer[:frame_size]
        return packets
