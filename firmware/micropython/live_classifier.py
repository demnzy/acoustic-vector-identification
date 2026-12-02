"""
Standalone end-to-end ESP32 acoustic classifier:
  INMP441 I2S mic (8 kHz) -> On-Chip DSP (48 features) -> ulab VectorNet -> Species
"""

import gc
import math
import time
from machine import I2S, Pin
from ulab import numpy as np
import dsp
import vectornet_ulab as vnet

SCK_PIN = 26
WS_PIN = 25
SD_PIN = 33

SAMPLE_RATE = 8000
WINDOW_SAMPLES = 5000  # 0.625 s (matches Wingbeats training window)
WINDOW_BYTES = WINDOW_SAMPLES * 2
RMS_THRESHOLD = 0.002  # Skip near-silence; lower/raise as needed


def verify_wav_pipeline(tables, model, wav_path="test_clip.wav"):
    y = dsp.load_wav_mono(wav_path)
    t0 = time.ticks_ms()
    feat = dsp.extract_features(y, tables)
    dsp_ms = time.ticks_diff(time.ticks_ms(), t0)
    del y
    gc.collect()

    pred, conf, nn_us, logits = vnet.predict(feat, model)
    print(
        "[WAV %s] %-20s | conf=%5.1f%% | logit=%.4f | dsp=%d ms | nn=%.2f ms"
        % (wav_path, vnet.SPECIES_NAMES[pred], conf * 100.0, float(logits[pred]), dsp_ms, nn_us / 1000.0)
    )


def capture_window(mic, raw_buf):
    """Fill raw_buf (WINDOW_BYTES) from I2S mic."""
    mv = memoryview(raw_buf)
    got = 0
    while got < WINDOW_BYTES:
        n = mic.readinto(mv[got:])
        if n > 0:
            got += n


def run_live(max_cycles=0):
    print("Loading DSP tables and VectorNet weights...")
    tables = dsp.load_dsp_tables("dsp_tables.bin")
    model = vnet.load_model("vectornet_weights.bin")
    gc.collect()
    print("Ready. Free RAM: %d bytes" % gc.mem_free())

    try:
        verify_wav_pipeline(tables, model, "test_clip.wav")
    except OSError:
        pass

    mic = I2S(
        0,
        sck=Pin(SCK_PIN),
        ws=Pin(WS_PIN),
        sd=Pin(SD_PIN),
        mode=I2S.RX,
        bits=16,
        format=I2S.MONO,
        rate=SAMPLE_RATE,
        ibuf=4096,
    )

    warmup = bytearray(1024)

    try:
        # Discard ~250 ms I2S power-up transient
        for _ in range(4):
            mic.readinto(warmup)
        del warmup
        gc.collect()

        print("Listening live on INMP441 (8 kHz, 0.625 s windows)... Ctrl+C to stop.")
        cycle = 0
        while max_cycles == 0 or cycle < max_cycles:
            cycle += 1
            gc.collect()
            raw_buf = bytearray(WINDOW_BYTES)
            capture_window(mic, raw_buf)

            samples = np.frombuffer(raw_buf, dtype=np.int16)
            y = samples * (1.0 / 32768.0)
            del samples, raw_buf
            gc.collect()

            # Remove DC offset in-place and compute RMS with zero extra 20 KB copies
            y -= float(np.mean(y))
            rms = math.sqrt(float(np.dot(y, y)) / float(WINDOW_SAMPLES))

            if rms < RMS_THRESHOLD:
                print("[%03d] RMS: %.5f | (quiet)" % (cycle, rms))
                del y
                gc.collect()
                continue

            t0 = time.ticks_ms()
            feat = dsp.extract_features(y, tables)
            dsp_ms = time.ticks_diff(time.ticks_ms(), t0)
            del y
            gc.collect()

            pred, conf, nn_us, logits = vnet.predict(feat, model)
            print(
                "[%03d] RMS: %.4f | %-20s (%5.1f%%) | DSP: %d ms | NN: %.2f ms"
                % (cycle, rms, vnet.SPECIES_NAMES[pred], conf * 100.0, dsp_ms, nn_us / 1000.0)
            )
            del feat, logits
            gc.collect()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        mic.deinit()


if __name__ == "__main__":
    run_live()
