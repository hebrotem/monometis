"""DM-Tac ZeroMQ receiver (unchanged from panda_data_collect_mini.py)."""
import io
import time
from dataclasses import dataclass

import numpy as np
import zmq


DMTAC_SCHEMA_VERSION = 1
DMTAC_RAW_SHAPE = (240, 320)
DMTAC_DEPTH_SHAPE = (240, 320)
DMTAC_SHEAR_SHAPE = (240, 320, 2)


@dataclass
class _DMTacSample:
    raw: np.ndarray
    depth: np.ndarray
    shear: np.ndarray
    timestamp: float

    def is_fresh(self, stale_seconds, now=None):
        if now is None:
            now = time.time()
        age = now - self.timestamp
        return np.isfinite(age) and -1.0 <= age <= stale_seconds


def _decode_dmtac_packet(payload):
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as packet:
            schema = int(np.asarray(packet["schema_version"]).item())
            timestamp = float(np.asarray(packet["dmtac_timestamp"]).item())
            raw = np.asarray(packet["dmtac_raw"])
            depth = np.asarray(packet["dmtac_depth"], dtype=np.float32)
            shear = np.asarray(packet["dmtac_shear"], dtype=np.float32)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid DM-Tac packet: {exc}") from exc

    if schema != DMTAC_SCHEMA_VERSION:
        raise ValueError(f"unsupported DM-Tac schema {schema}; expected {DMTAC_SCHEMA_VERSION}")
    if not np.isfinite(timestamp):
        raise ValueError("DM-Tac timestamp must be finite")
    if raw.shape != DMTAC_RAW_SHAPE or raw.dtype != np.uint8:
        raise ValueError(f"DM-Tac raw must be uint8 {DMTAC_RAW_SHAPE}, got {raw.dtype} {raw.shape}")
    if depth.shape != DMTAC_DEPTH_SHAPE:
        raise ValueError(f"DM-Tac depth must be {DMTAC_DEPTH_SHAPE}, got {depth.shape}")
    if shear.shape != DMTAC_SHEAR_SHAPE:
        raise ValueError(f"DM-Tac shear must be {DMTAC_SHEAR_SHAPE}, got {shear.shape}")
    if not np.isfinite(depth).all() or not np.isfinite(shear).all():
        raise ValueError("DM-Tac depth and shear must contain finite values")

    return _DMTacSample(
        raw=np.ascontiguousarray(raw, dtype=np.uint8),
        depth=np.ascontiguousarray(depth, dtype=np.float32),
        shear=np.ascontiguousarray(shear, dtype=np.float32),
        timestamp=timestamp,
    )


class _DMTacReceiver:
    def __init__(self, endpoint, stale_seconds):
        self.endpoint = str(endpoint)
        self.stale_seconds = float(stale_seconds)
        self.latest = None
        self.last_warning = 0.0
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.connect(self.endpoint)
        print(f"[DM-Tac receiver] subscribed to {self.endpoint}", flush=True)

    def get_observation(self):
        try:
            payload = self.socket.recv(flags=zmq.NOBLOCK)
            self.latest = _decode_dmtac_packet(payload)
        except zmq.Again:
            pass
        except ValueError as exc:
            now = time.time()
            if now - self.last_warning >= 2.0:
                print(f"[DM-Tac receiver] {exc}", flush=True)
                self.last_warning = now

        now = time.time()
        if self.latest is None:
            if now - self.last_warning >= 2.0:
                print(f"[DM-Tac receiver] waiting for packets on {self.endpoint}", flush=True)
                self.last_warning = now
            return {
                "dmtac_raw": np.zeros(DMTAC_RAW_SHAPE, dtype=np.uint8),
                "dmtac_depth": np.zeros(DMTAC_DEPTH_SHAPE, dtype=np.float32),
                "dmtac_shear": np.zeros(DMTAC_SHEAR_SHAPE, dtype=np.float32),
                "dmtac_timestamp": np.array(np.nan, dtype=np.float64),
            }

        if not self.latest.is_fresh(self.stale_seconds, now=now) and now - self.last_warning >= 2.0:
            print(f"[DM-Tac receiver] stream stale: latest packet {now - self.latest.timestamp:.3f}s old", flush=True)
            self.last_warning = now

        return {
            "dmtac_raw": self.latest.raw,
            "dmtac_depth": self.latest.depth,
            "dmtac_shear": self.latest.shear,
            "dmtac_timestamp": np.array(self.latest.timestamp, dtype=np.float64),
        }

    def close(self):
        self.socket.close(linger=0)
        self.context.term()
