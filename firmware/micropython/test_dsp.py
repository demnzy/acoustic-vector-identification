import gc
import time
from ulab import numpy as np
import dsp

tables = dsp.load_dsp_tables("dsp_tables.bin")
y = dsp.load_wav_mono("test_clip.wav")

t0 = time.ticks_ms()
feat = dsp.extract_features(y, tables)
elapsed_ms = time.ticks_diff(time.ticks_ms(), t0)

with open("test_clip_ref.bin", "rb") as f:
    ref = np.frombuffer(f.read(), dtype=np.float)

diffs = abs(feat - ref)
max_diff = float(np.max(diffs))
worst_idx = int(np.argmax(diffs))

print("DSP time: %d ms | free RAM: %d B" % (elapsed_ms, gc.mem_free()))
print("Max abs diff vs PC: %.6f (feature %d)" % (max_diff, worst_idx))
print("ESP32[:5]:", [round(float(feat[i]), 4) for i in range(5)])
print("PC   [:5]:", [round(float(ref[i]), 4) for i in range(5)])
