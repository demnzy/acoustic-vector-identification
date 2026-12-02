"""
INT8-quantized VectorNet inference using ulab.numpy on ESP32.
Reads per-row INT8 weights (~21 KB) from vectornet_weights.bin (magic 'VNQ8').
"""

import gc
import math
import struct
import time
from ulab import numpy as np

SPECIES_NAMES = (
    "Ae. aegypti",
    "Ae. albopictus",
    "An. arabiensis",
    "An. gambiae",
    "C. pipiens",
    "C. quinquefasciatus",
    "Background",
)


def _read_f32(f, count):
    raw = f.read(count * 4)
    if len(raw) != count * 4:
        raise ValueError("Short float32 read from vectornet_weights.bin")
    return np.frombuffer(raw, dtype=np.float)


def _read_i8(f, count):
    raw = f.read(count)
    if len(raw) != count:
        raise ValueError("Short int8 read from vectornet_weights.bin")
    return np.frombuffer(raw, dtype=np.int8)


def load_model(path="vectornet_weights.bin"):
    """Load INT8 per-row quantized weights and StandardScaler params (~21 KB RAM)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"VNQ8":
            raise ValueError("Expected VNQ8 quantized weights file")
        in_f, h1, h2, n_cls = struct.unpack("<IIII", f.read(16))
        mean = _read_f32(f, in_f)
        scale = _read_f32(f, in_f)

        q1 = _read_i8(f, h1 * in_f).reshape((h1, in_f))
        s1 = _read_f32(f, h1)
        b1 = _read_f32(f, h1)

        q2 = _read_i8(f, h2 * h1).reshape((h2, h1))
        s2 = _read_f32(f, h2)
        b2 = _read_f32(f, h2)

        q3 = _read_i8(f, n_cls * h2).reshape((n_cls, h2))
        s3 = _read_f32(f, n_cls)
        b3 = _read_f32(f, n_cls)
    gc.collect()
    return mean, scale, q1, s1, b1, q2, s2, b2, q3, s3, b3, n_cls


def softmax_conf(logits, pred_idx, n_cls):
    max_l = float(np.max(logits))
    exps = [math.exp(float(logits[c]) - max_l) for c in range(n_cls)]
    return exps[pred_idx] / sum(exps)


def predict(raw_features, model):
    mean, scale, q1, s1, b1, q2, s2, b2, q3, s3, b3, n_cls = model
    t0 = time.ticks_us()
    x = (raw_features - mean) / scale
    h1 = np.maximum(np.dot(q1, x) * s1 + b1, 0.0)
    h2 = np.maximum(np.dot(q2, h1) * s2 + b2, 0.0)
    logits = np.dot(q3, h2) * s3 + b3
    latency_us = time.ticks_diff(time.ticks_us(), t0)

    pred = int(np.argmax(logits))
    conf = softmax_conf(logits, pred, n_cls)
    return pred, conf, latency_us, logits
