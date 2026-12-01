import array
import gc
import micropython
import sys
import time

NUM_FEATURES = 48
HIDDEN1 = 128
HIDDEN2 = 64
NUM_CLASSES = 6

SPECIES_NAMES = (
    "Ae. aegypti",
    "Ae. albopictus",
    "An. arabiensis",
    "An. gambiae",
    "C. pipiens",
    "C. quinquefasciatus",
)


def _read_f32(f, count):
    buf = array.array("f", (0.0 for _ in range(count)))
    if f.readinto(buf) != count * 4:
        raise ValueError("Truncated weights file")
    return buf


def load_weights(path="vectornet_weights.bin"):
    with open(path, "rb") as f:
        mean = _read_f32(f, NUM_FEATURES)
        scale = _read_f32(f, NUM_FEATURES)
        w1 = _read_f32(f, HIDDEN1 * NUM_FEATURES)
        b1 = _read_f32(f, HIDDEN1)
        w2 = _read_f32(f, HIDDEN2 * HIDDEN1)
        b2 = _read_f32(f, HIDDEN2)
        w3 = _read_f32(f, NUM_CLASSES * HIDDEN2)
        b3 = _read_f32(f, NUM_CLASSES)
        ref_raw = _read_f32(f, NUM_FEATURES)
        ref_logits = _read_f32(f, NUM_CLASSES)
    gc.collect()
    return mean, scale, w1, b1, w2, b2, w3, b3, ref_raw, ref_logits


_x_norm = array.array("f", (0.0 for _ in range(NUM_FEATURES)))
_h1 = array.array("f", (0.0 for _ in range(HIDDEN1)))
_h2 = array.array("f", (0.0 for _ in range(HIDDEN2)))
_logits = array.array("f", (0.0 for _ in range(NUM_CLASSES)))


@micropython.native
def _standardize(raw, mean, scale, out, n):
    i = 0
    while i < n:
        out[i] = (raw[i] - mean[i]) / scale[i]
        i += 1


@micropython.native
def _dense(x, w, b, out, in_dim, out_dim, apply_relu):
    o = 0
    row = 0
    while o < out_dim:
        acc = b[o]
        i = 0
        while i < in_dim:
            acc += w[row + i] * x[i]
            i += 1
        if apply_relu and acc < 0.0:
            acc = 0.0
        out[o] = acc
        row += in_dim
        o += 1


def predict(raw_features, weights):
    mean, scale, w1, b1, w2, b2, w3, b3 = weights[:8]
    t0 = time.ticks_us()
    _standardize(raw_features, mean, scale, _x_norm, NUM_FEATURES)
    _dense(_x_norm, w1, b1, _h1, NUM_FEATURES, HIDDEN1, True)
    _dense(_h1, w2, b2, _h2, HIDDEN1, HIDDEN2, True)
    _dense(_h2, w3, b3, _logits, HIDDEN2, NUM_CLASSES, False)
    latency_us = time.ticks_diff(time.ticks_us(), t0)

    pred = 0
    best = _logits[0]
    for c in range(1, NUM_CLASSES):
        if _logits[c] > best:
            best = _logits[c]
            pred = c
    return pred, latency_us, _logits


def run_boot_check(weights):
    ref_raw, ref_logits = weights[8], weights[9]
    pred, latency_us, logits = predict(ref_raw, weights)
    max_diff = max(abs(logits[c] - ref_logits[c]) for c in range(NUM_CLASSES))
    print(
        "Boot check: %s (logit=%.4f, max_diff=%.6f, latency=%d us)"
        % (SPECIES_NAMES[pred], logits[pred], max_diff, latency_us)
    )


def main():
    weights = load_weights("vectornet_weights.bin")
    run_boot_check(weights)
    print("READY")

    raw_buf = array.array("f", (0.0 for _ in range(NUM_FEATURES)))

    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                continue
            line = line.strip()
            if not line:
                continue

            parts = line.split(",")
            if len(parts) != NUM_FEATURES:
                print("ERR,expected_%d_got_%d" % (NUM_FEATURES, len(parts)))
                continue

            try:
                for i in range(NUM_FEATURES):
                    raw_buf[i] = float(parts[i])
            except ValueError:
                print("ERR,parse_float_failed")
                continue

            pred, latency_us, logits = predict(raw_buf, weights)
            logit_str = ",".join("%.5f" % logits[c] for c in range(NUM_CLASSES))
            print("PRED,%d,%d,%s" % (pred, latency_us, logit_str))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
