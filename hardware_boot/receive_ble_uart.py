"""Adapt the supplied UB/CRC/UTC UART receiver to FGP's six/five-slot buffers."""
from collections import Counter
import time

import numpy as np

from .receive_085_COM import GarmentFrame
from .smartwear_uart import protocol as wire
from .smartwear_uart.receive_imu import ReceiverSession


class BleUartParser:
    def __init__(self, write=None):
        self.decoder = wire.StreamDecoder()
        self.session = ReceiverSession()
        self.write = write
        self.stats = Counter()
        self.latest_metadata = {}

    def feed(self, chunk, received_at=None, received_utc_ns=None):
        received_at = time.monotonic() if received_at is None else received_at
        received_utc_ns = time.time_ns() if received_utc_ns is None else received_utc_ns
        receive_ns = int(received_at * 1e9)
        self.stats['bytes'] += len(chunk)
        frames = []
        for packet in self.decoder.feed(chunk):
            self.stats['packets'] += 1
            self.stats['type_' + str(packet.message_type)] += 1
            if packet.message_type != wire.UART_TYPE_RAW_IMU:
                if packet.message_type in (wire.UART_TYPE_TQ_REQUEST, wire.UART_TYPE_NRF_CLOCK_REQUEST):
                    if self.write is not None:
                        self.session.handle_packet(packet, received_utc_ns, receive_ns, self.write)
                        self.stats['time_responses'] += 1
                else:
                    self.session.handle_packet(packet, received_utc_ns, receive_ns, self.write)
                continue
            decoded = wire.decode_raw_imu_frame(packet.payload)
            metadata = self.session.tracker.observe(packet.device, decoded['updateSequence'], receive_ns)
            self.latest_metadata[packet.device] = {**metadata, 'updateSequence': decoded['updateSequence'],
                'utcValid': decoded['utcValid'], 'frameUtcNs': decoded['frameUtcNs']}
            # Retransmission is not a fresh measurement for the outage gate.
            if metadata['updateDelta'] == 0:
                self.stats['duplicates'] += 1
                continue
            data = np.zeros((6, 7), dtype=np.float32)
            valid = np.zeros(6, dtype=bool)
            ticks = []
            for slot, imu in enumerate(decoded['imus']):
                ticks.append(imu['sampleTimeFine'])
                xyzw = np.asarray(imu['quaternionXYZW'], dtype=np.float32)
                norm = float(np.linalg.norm(xyzw))
                valid[slot] = 0.9 <= norm <= 1.1
                if valid[slot]:
                    data[slot, :3] = imu['acceleration']
                    data[slot, 3:] = xyzw[[3, 0, 1, 2]] / norm
            frames.append(GarmentFrame(packet.device, data, valid, tuple(ticks), received_at, packet.pack()))
            self.stats['frames'] += 1
            self.stats['link_' + str(packet.device)] += 1
        return frames
