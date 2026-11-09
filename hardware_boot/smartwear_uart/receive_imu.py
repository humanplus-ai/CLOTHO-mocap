#!/usr/bin/env python3
"""Read the receiver's mixed UART stream, answer UTC requests, and emit IMU JSON.

python3 receive_imu.py --port /dev/ttyUSB0 > capture.jsonl
Each device has an independent updateSequence baseline; restart after a garment
reboots. unobservedUpdates combines pending overwrite and downstream loss. The
host clock must already be synchronized by NTP/Chrony/Windows Time Service.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

try:
    from .protocol import (
        NrfClockRequestV1, SmoothedRttFilter, StreamDecoder, SyncReportV1,
        TimeRequestV2, UART_TYPE_NRF_CLOCK_REQUEST,
        UART_TYPE_NRF_CLOCK_RESPONSE, UART_TYPE_NT_REPORT,
        UART_TYPE_RAW_IMU, UART_TYPE_TQ_REQUEST, UART_TYPE_TR_RESPONSE,
        UartTimePacket, UpdateSequenceTracker, decode_raw_imu_frame,
        make_nrf_clock_response, make_time_response,
    )
except ImportError:  # Direct execution: python receive_imu.py ...
    from protocol import (
        NrfClockRequestV1, SmoothedRttFilter, StreamDecoder, SyncReportV1,
        TimeRequestV2, UART_TYPE_NRF_CLOCK_REQUEST,
        UART_TYPE_NRF_CLOCK_RESPONSE, UART_TYPE_NT_REPORT,
        UART_TYPE_RAW_IMU, UART_TYPE_TQ_REQUEST, UART_TYPE_TR_RESPONSE,
        UartTimePacket, UpdateSequenceTracker, decode_raw_imu_frame,
        make_nrf_clock_response, make_time_response,
    )


SAMPLE_TIME_FINE_TICK_NS = 100_000
SAMPLE_TIME_FINE_MODULUS = 1 << 32
PHYSICAL_IMU_WIRE_SLOTS = {
    0: (0, 1, 2, 3, 4, 5),
    1: (0, 1, 2, 4, 5),
}


def sample_end_to_end_latency_ms(
    sample_time_fine: int,
    host_receive_utc_ns: int,
    utc_valid: bool,
) -> float | None:
    """Return sensor-sample-to-host latency, preserving clock-sync errors.

    sampleTimeFine is the low 32 bits of UTC in 100 us ticks.  Select the
    nearest 32-bit epoch to the host receive timestamp so the calculation also
    works across the roughly 4.97-day counter wrap.
    """
    if not utc_valid or host_receive_utc_ns <= 0:
        return None
    host_ticks = host_receive_utc_ns // SAMPLE_TIME_FINE_TICK_NS
    epoch = host_ticks & ~(SAMPLE_TIME_FINE_MODULUS - 1)
    candidates = (
        epoch + sample_time_fine,
        epoch + sample_time_fine - SAMPLE_TIME_FINE_MODULUS,
        epoch + sample_time_fine + SAMPLE_TIME_FINE_MODULUS,
    )
    sample_ticks = min(candidates, key=lambda value: abs(host_ticks - value))
    sample_utc_ns = sample_ticks * SAMPLE_TIME_FINE_TICK_NS
    return (host_receive_utc_ns - sample_utc_ns) / 1e6


def select_physical_imus(device: int, wire_imus: list[dict]) -> list[dict]:
    """Map the six wire slots to the IMUs physically fitted per garment."""
    selected = []
    for wire_index in PHYSICAL_IMU_WIRE_SLOTS.get(device, ()):
        if wire_index >= len(wire_imus):
            continue
        imu = dict(wire_imus[wire_index])
        imu['imuSlot'] = wire_index + 1
        selected.append(imu)
    return selected


class ReceiverSession:
    """Single-owner UART session for IMU decoding and both UTC response paths."""

    def __init__(self):
        self.tr_filters = {0: SmoothedRttFilter(), 1: SmoothedRttFilter()}
        self.nrf_clock_filter = SmoothedRttFilter()
        self.tracker = UpdateSequenceTracker()
        self.last_sync_report = {}

    def handle_packet(
        self,
        packet: UartTimePacket,
        received_utc_ns: int,
        received_monotonic_ns: int,
        write,
        utc_now=time.time_ns,
    ) -> dict | None:
        if packet.message_type == UART_TYPE_TQ_REQUEST:
            request = TimeRequestV2.unpack(packet.payload)
            response = make_time_response(
                request, received_utc_ns, utc_now(), self.tr_filters[packet.device]
            )
            write(UartTimePacket(
                UART_TYPE_TR_RESPONSE, packet.device, response.pack()
            ).pack())
            return None

        if packet.message_type == UART_TYPE_NRF_CLOCK_REQUEST:
            request = NrfClockRequestV1.unpack(packet.payload)
            response = make_nrf_clock_response(
                request, received_utc_ns, utc_now(), self.nrf_clock_filter
            )
            write(UartTimePacket(
                UART_TYPE_NRF_CLOCK_RESPONSE, packet.device, response.pack()
            ).pack())
            return None

        if packet.message_type == UART_TYPE_NT_REPORT:
            self.last_sync_report[packet.device] = SyncReportV1.unpack(packet.payload)
            return None

        if packet.message_type != UART_TYPE_RAW_IMU:
            return None

        decoded = decode_raw_imu_frame(packet.payload)
        # The 136-byte wire frame always has six records. Upper uses slots
        # 1..6; lower is designed without slot 4 and uses 1, 2, 3, 5 and 6.
        decoded['imus'] = select_physical_imus(packet.device, decoded['imus'])
        for imu in decoded['imus']:
            imu['endToEndLatencyMs'] = sample_end_to_end_latency_ms(
                imu['sampleTimeFine'], received_utc_ns, decoded['utcValid']
            )
        row = {
            'device': packet.device,
            'receiveNs': received_monotonic_ns,
            **decoded,
        }
        row.update(self.tracker.observe(
            packet.device, decoded['updateSequence'], received_monotonic_ns
        ))
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baudrate', type=int, default=460800)
    parser.add_argument(
        '--no-time-sync', action='store_true',
        help='passively decode IMU frames without answering TQ/UQ UTC requests',
    )
    parser.add_argument(
        '--status-interval', type=float, default=5.0,
        help='seconds between diagnostic messages on stderr; 0 disables them',
    )
    args = parser.parse_args()
    if args.status_interval < 0:
        parser.error('--status-interval must be non-negative')
    import serial
    stream = StreamDecoder()
    session = ReceiverSession()
    total_bytes = 0
    packet_counts = {}
    last_status = time.monotonic()
    with serial.Serial(args.port, args.baudrate, timeout=0.1) as port:
        print(
            f"已打开 {args.port}，{args.baudrate}/8N1；正在等待 UB 数据，"
            "按 Ctrl+C 退出。诊断信息输出到 stderr，不会混入 JSONL。",
            file=sys.stderr,
            flush=True,
        )
        while True:
            chunk = port.read(port.in_waiting or 1)
            total_bytes += len(chunk)
            # Capture the host UTC edge immediately after the OS read returns.
            received_utc_ns = time.time_ns()
            received_monotonic_ns = time.monotonic_ns()
            for packet in stream.feed(chunk):
                packet_counts[packet.message_type] = (
                    packet_counts.get(packet.message_type, 0) + 1
                )
                if args.no_time_sync and packet.message_type in (
                    UART_TYPE_TQ_REQUEST, UART_TYPE_NRF_CLOCK_REQUEST
                ):
                    continue
                row = session.handle_packet(
                    packet,
                    received_utc_ns,
                    received_monotonic_ns,
                    port.write,
                )
                if row is not None:
                    print(json.dumps(row), flush=True)

            now = time.monotonic()
            if (args.status_interval and
                    now - last_status >= args.status_interval):
                valid_packets = sum(packet_counts.values())
                imu_packets = packet_counts.get(UART_TYPE_RAW_IMU, 0)
                if total_bytes == 0:
                    message = (
                        "尚未收到任何串口字节；请检查 COM 口、共地、"
                        "接收器 TX→主机 RX 以及波特率。"
                    )
                elif valid_packets == 0:
                    message = (
                        f"已收到 {total_bytes} 字节，但没有合法 UB 帧；"
                        "请检查波特率、接线和接收器固件版本。"
                    )
                elif imu_packets == 0:
                    message = (
                        f"已解析 {valid_packets} 个 UB 帧，但尚无 IMU 数据；"
                        "请检查上下衣连接灯、Notify 订阅和采集状态。"
                    )
                else:
                    message = (
                        f"运行正常：累计 {total_bytes} 字节、"
                        f"{valid_packets} 个 UB 帧、{imu_packets} 个 IMU 帧。"
                    )
                print(message, file=sys.stderr, flush=True)
                last_status = now


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("已停止。", file=sys.stderr)
