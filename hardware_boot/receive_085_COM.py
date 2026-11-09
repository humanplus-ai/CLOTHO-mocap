"""Garment147 and legacy341 serial input; m/s^2 acceleration and wxyz quaternions.

Raw frames retain six slots per link. Legacy model buffers expose upper 6 and
lower 5 slots. Structural framing checks are not a verified checksum.
"""

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import struct
import threading
import time

import numpy as np
import serial
import serial.tools.list_ports as list_ports

DEFAULT_BAUD = 460800
FRAME_SIZE = 147
HEADER = b"\x42\x01\x03"
PAYLOAD_HEADER = b"\xff\xfe\x89\x00"
DEFAULT_UPPER_LINK = 0
DEFAULT_LOWER_MISSING_SLOT = 3

data_up_buffer = deque(maxlen=128)
data_down_buffer = deque(maxlen=128)
raw_up_frames = deque(maxlen=128)
raw_down_frames = deque(maxlen=128)
data_buffer_1 = data_up_buffer
data_buffer_2 = data_down_buffer
_buffer_lock = threading.RLock()


@dataclass
class GarmentFrame:
    link: int
    data: np.ndarray
    valid: np.ndarray
    ticks: tuple
    received_at: float
    raw: bytes


def decode_frame(binary_data, received_at=None):
    """Decode one frame without deleting physical slots or removing gravity."""
    frame = bytes(binary_data)
    if len(frame) != FRAME_SIZE or frame[:3] != HEADER:
        raise ValueError("Invalid garment frame header/size")
    if frame[3] not in (0, 1) or frame[4:7] != b"\x00\x89\x00":
        raise ValueError("Invalid garment transport prefix/link")
    # Link metadata precedes this payload. Attaching the following prefix as
    # a trailer mislabels frames whenever links repeat or status text intervenes.
    payload = frame[7:]
    if payload[:4] != PAYLOAD_HEADER or payload[124:128] != b"\x55\x54\x02\x00":
        raise ValueError("Invalid garment payload header/structure")
    data = np.zeros((6, 7), dtype=np.float32)
    valid = np.zeros(6, dtype=bool)
    ticks = []
    for slot in range(6):
        offset = 4 + 20 * slot
        ticks.append(struct.unpack_from("<H", payload, offset)[0])
        values = struct.unpack_from("<7h", payload, offset + 6)
        data[slot, :3] = np.asarray(values[:3], dtype=np.float32) / 256.0
        xyzw = np.asarray(values[3:], dtype=np.float32) / 16384.0
        norm = float(np.linalg.norm(xyzw))
        valid[slot] = 0.9 <= norm <= 1.1
        if valid[slot]:
            data[slot, 3:] = xyzw[[3, 0, 1, 2]] / norm
        else:
            data[slot] = 0
    return GarmentFrame(frame[3], data, valid, tuple(ticks),
                        time.monotonic() if received_at is None else received_at, frame)


class FrameParser:
    """Resynchronize after status text, noise, incomplete and corrupt frames."""

    header = HEADER
    frame_size = FRAME_SIZE
    decode = staticmethod(decode_frame)

    def __init__(self):
        self.buffer = bytearray()
        self.stats = Counter()

    def feed(self, chunk, received_at=None):
        self.buffer.extend(chunk)
        frames = []
        while True:
            start = self.buffer.find(self.header)
            if start < 0:
                discard = max(0, len(self.buffer) - len(self.header) + 1)
                del self.buffer[:discard]
                self.stats["discarded_bytes"] += discard
                break
            if start:
                del self.buffer[:start]
                self.stats["discarded_bytes"] += start
            if len(self.buffer) < self.frame_size:
                break
            try:
                frame = self.decode(self.buffer[:self.frame_size], received_at)
            except ValueError:
                del self.buffer[0]
                self.stats["bad_candidates"] += 1
                self.stats["discarded_bytes"] += 1
                continue
            del self.buffer[:self.frame_size]
            frames.append(frame)
            self.stats["frames"] += 1
            self.stats[f"link_{frame.link}"] += 1
            self.stats["invalid_slots"] += int((~frame.valid).sum())
        return frames


class FrameRouter:
    def __init__(self, upper_buffer=None, lower_buffer=None,
                 upper_link=DEFAULT_UPPER_LINK,
                 lower_missing_slot=DEFAULT_LOWER_MISSING_SLOT, sampling="latest"):
        if upper_link not in (0, 1) or lower_missing_slot not in range(6):
            raise ValueError("upper_link must be 0/1; lower_missing_slot must be 0..5")
        self.upper_buffer = data_up_buffer if upper_buffer is None else upper_buffer
        self.lower_buffer = data_down_buffer if lower_buffer is None else lower_buffer
        self.upper_link = upper_link
        self.lower_slots = [s for s in range(6) if s != lower_missing_slot]
        self.stats = Counter()
        self.last_received = {"upper": None, "lower": None}
        if sampling != "latest":
            raise ValueError("Only original latest-frame sampling is supported")

    def publish_pair(self, upper, lower, pair_time):
        self.upper_buffer.append(upper.copy())
        self.lower_buffer.append(lower.copy())
        self.stats["pairs"] += 1
        self.stats["upper_frames"] += 1
        self.stats["lower_frames"] += 1
        self.last_received.update(upper=pair_time, lower=pair_time)

    def push(self, frame):
        is_upper = frame.link == self.upper_link
        slots = list(range(6)) if is_upper else self.lower_slots
        with _buffer_lock:
            (raw_up_frames if is_upper else raw_down_frames).append(frame)
            if not frame.valid[slots].all():
                self.stats["invalid_frames"] += 1
                return False
            target = self.upper_buffer if is_upper else self.lower_buffer
            target.append(frame.data[slots].copy())
            self.stats["upper_frames" if is_upper else "lower_frames"] += 1
            self.last_received["upper" if is_upper else "lower"] = frame.received_at
            self.stats["pairs"] = min(self.stats["upper_frames"], self.stats["lower_frames"])
            return True


def reset_buffers():
    with _buffer_lock:
        for buffer in (data_up_buffer, data_down_buffer, raw_up_frames, raw_down_frames):
            buffer.clear()


def get_latest_pair():
    """Read each buffer's latest frame without consuming or expiring it."""
    with _buffer_lock:
        if not data_up_buffer or not data_down_buffer:
            return None
        return data_up_buffer[-1].copy(), data_down_buffer[-1].copy()


def calibration_data(upper_order, lower_order, count=60):
    """Keep the original independent-buffer arithmetic calibration averages."""
    with _buffer_lock:
        if not data_up_buffer or not data_down_buffer:
            raise ValueError("Need upper and lower frames for calibration")
        upper = np.stack(list(data_up_buffer)[-count:])[:, upper_order].mean(axis=0)
        lower = np.stack(list(data_down_buffer)[-count:])[:, lower_order].mean(axis=0)
    return np.concatenate((upper, lower), axis=0)


def find_ch340_ports():
    return [{"device": p.device, "desc": p.description, "hwid": p.hwid}
            for p in list_ports.comports()
            if "CH340" in p.description.upper() or (p.vid, p.pid) == (0x1A86, 0x7523)]


class MultiPortManager:
    def __init__(self, upper_link=DEFAULT_UPPER_LINK,
                 lower_missing_slot=DEFAULT_LOWER_MISSING_SLOT,
                 protocol="legacy341", sampling="latest"):
        if protocol not in ("ble_uart", "garment147", "legacy341"):
            raise ValueError("Unknown serial protocol")
        if sampling != "latest":
            raise ValueError("Only original latest-frame sampling is supported")
        self.active_ports = {}
        self.frame_size = {"ble_uart": 146, "garment147": FRAME_SIZE, "legacy341": 341}[protocol]
        self.protocol = protocol
        self.sampling = sampling
        self.upper_link = upper_link
        self.lower_missing_slot = lower_missing_slot
        self.stop_event = threading.Event()
        self.threads = []
        self.parsers = {}
        self.routers = {}
        self.started_at = None

    def connect_devices(self, max_devices=1, port=None, baudrate=DEFAULT_BAUD):
        ports = [port] if port else [p["device"] for p in find_ch340_ports()[:max_devices]]
        self.stop_event.clear()
        self.started_at = time.monotonic()
        for name in ports:
            if name in self.active_ports:
                continue
            try:
                ser = serial.Serial(name, baudrate, timeout=0.1, write_timeout=0.5)
                self.active_ports[name] = (ser, bytearray())
                print(f"Connected {name} @ {baudrate}; {self.protocol}/{self.sampling}; upper link={self.upper_link}, "
                      f"lower missing slot={self.lower_missing_slot}", flush=True)
            except serial.SerialException as error:
                logging.error("Cannot open %s: %s", name, error)
        return len(self.active_ports)

    def check_health(self, stale_timeout=2.0, now=None):
        """Fail on a dead receiver or a garment that stops producing valid frames."""
        if not self.threads or any(not thread.is_alive() for thread in self.threads):
            raise ConnectionError("Serial receiver thread exited; reconnect and restart")
        if stale_timeout is None:
            return
        if not np.isfinite(stale_timeout) or stale_timeout <= 0:
            raise ValueError("stale_timeout must be positive")
        now = time.monotonic() if now is None else now
        with _buffer_lock:
            for label in ("upper", "lower"):
                received = [router.last_received[label] for router in self.routers.values()
                            if router.last_received[label] is not None]
                last = max(received) if received else self.started_at
                if last is None or now - last >= stale_timeout:
                    raise TimeoutError("No new valid " + label + " IMU frames for " +
                                       str(stale_timeout) + " seconds; restart and recalibrate")

    def frame_counts(self):
        """Valid frames accepted so far; an unchanged count means no new data.

        @returns Tuple ``(upper, lower)`` of cumulative valid frame counts.
        """
        with _buffer_lock:
            return tuple(sum(router.stats[label + "_frames"] for router in self.routers.values())
                         for label in ("upper", "lower"))

    def close_all(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=2)
        for ser, _ in list(self.active_ports.values()):
            ser.close()
        self.active_ports.clear()


def data_handler(ser, buffer, frame_size, data_buffer_1, data_buffer_2,
                 stop_event=None, parser=None, router=None):
    if frame_size not in (146, FRAME_SIZE, 341):
        raise ValueError("Unsupported serial frame size")
    stop_event = threading.Event() if stop_event is None else stop_event
    if frame_size == 146:
        from hardware_boot.receive_ble_uart import BleUartParser
        parser = BleUartParser(write=ser.write) if parser is None else parser
        router = FrameRouter(data_buffer_1, data_buffer_2) if router is None else router
    elif frame_size == 341:
        from hardware_boot.receive_085_legacy import LegacyFrameParser, LegacyFrameRouter
        parser = LegacyFrameParser() if parser is None else parser
        router = LegacyFrameRouter(data_buffer_1, data_buffer_2) if router is None else router
    else:
        parser = FrameParser() if parser is None else parser
        router = FrameRouter(data_buffer_1, data_buffer_2) if router is None else router
    try:
        while not stop_event.is_set():
            chunk = ser.read(min(ser.in_waiting or 1, 8192))
            received_utc_ns = time.time_ns()
            received_at = time.monotonic()
            if chunk:
                frames = (parser.feed(chunk, received_at=received_at, received_utc_ns=received_utc_ns)
                          if frame_size == 146 else parser.feed(chunk, received_at=received_at))
                for frame in frames:
                    router.push(frame)
    except (serial.SerialException, OSError) as error:
        if not stop_event.is_set():
            logging.error("Serial receiver stopped: %s", error)


def start_data_threads(port_manager, data_buffer_1, data_buffer_2):
    for port_name, (ser, buffer) in port_manager.active_ports.items():
        parser, router = make_pipeline(port_manager, data_buffer_1, data_buffer_2)
        if port_manager.protocol == "ble_uart":
            parser.write = ser.write
        port_manager.parsers[port_name] = parser
        port_manager.routers[port_name] = router
        thread = threading.Thread(target=data_handler,
            args=(ser, buffer, port_manager.frame_size, data_buffer_1, data_buffer_2,
                  port_manager.stop_event, parser, router), name=f"Serial-{port_name}", daemon=True)
        thread.start()
        port_manager.threads.append(thread)
    return port_manager.threads


def make_pipeline(manager, upper_buffer=None, lower_buffer=None):
    if manager.protocol == "ble_uart":
        from hardware_boot.receive_ble_uart import BleUartParser
        return BleUartParser(), FrameRouter(upper_buffer, lower_buffer, manager.upper_link,
            manager.lower_missing_slot, sampling=manager.sampling)
    if manager.protocol == "legacy341":
        from hardware_boot.receive_085_legacy import LegacyFrameParser, LegacyFrameRouter
        return LegacyFrameParser(), LegacyFrameRouter(
            upper_buffer, lower_buffer, sampling=manager.sampling)
    return FrameParser(), FrameRouter(upper_buffer, lower_buffer, manager.upper_link,
        manager.lower_missing_slot, sampling=manager.sampling)


def DecodeData(binary_data, data_buffer_1, data_buffer_2):
    """Compatibility single-frame decoder; streaming callers use FrameRouter."""
    if len(binary_data) == 341:
        from hardware_boot.receive_085_legacy import decode_legacy_frame
        frame = decode_legacy_frame(binary_data)
        with _buffer_lock:
            data_buffer_1.append(frame.data[:6].copy())
            data_buffer_2.append(frame.data[6:].copy())
        return frame
    frame = decode_frame(binary_data)
    with _buffer_lock:
        is_upper = frame.link == DEFAULT_UPPER_LINK
        (raw_up_frames if is_upper else raw_down_frames).append(frame)
        slots = list(range(6)) if is_upper else [0, 1, 2, 4, 5]
        if frame.valid[slots].all():
            (data_buffer_1 if is_upper else data_buffer_2).append(frame.data[slots].copy())
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=None)
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--protocol", choices=("ble_uart", "garment147", "legacy341"), default="ble_uart")
    parser.add_argument("--sampling", choices=("latest",), default="latest")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--upper-link", type=int, choices=(0, 1), default=DEFAULT_UPPER_LINK)
    parser.add_argument("--lower-missing-slot", type=int, choices=range(6),
                        default=DEFAULT_LOWER_MISSING_SLOT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    reset_buffers()
    manager = MultiPortManager(args.upper_link, args.lower_missing_slot,
                               args.protocol, args.sampling)
    decoder, router = make_pipeline(manager)
    if args.replay:
        with args.replay.open("rb") as source:
            while chunk := source.read(73):
                for frame in decoder.feed(chunk):
                    router.push(frame)
    else:
        if not manager.connect_devices(port=args.port, baudrate=args.baud):
            return 1
        try:
            start_data_threads(manager, data_up_buffer, data_down_buffer)
            time.sleep(args.seconds)
        except KeyboardInterrupt:
            pass
        finally:
            manager.close_all()
    decoders = manager.parsers.values() if manager.parsers else [decoder]
    routers = manager.routers.values() if manager.routers else [router]
    report = {"source": str(args.replay) if args.replay else args.port or "CH340 auto",
              "upper_link": args.upper_link, "lower_missing_slot": args.lower_missing_slot,
              "protocol": args.protocol, "sampling": args.sampling,
              "parser": dict(sum((p.stats for p in decoders), Counter())),
              "router": dict(sum((r.stats for r in routers), Counter())),
              "buffered_pairs": min(len(data_up_buffer), len(data_down_buffer)), "raw_shape_per_link": [6, 7],
              "model_buffer_shapes": [[6, 7], [5, 7]],
              "last_upper_valid": raw_up_frames[-1].valid.tolist() if raw_up_frames else None,
              "last_lower_valid": raw_down_frames[-1].valid.tolist() if raw_down_frames else None,
              "replay_timing": "host processing time; does not reproduce capture timing" if args.replay else None}
    print(json.dumps(report, indent=2), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["router"].get("pairs", 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
