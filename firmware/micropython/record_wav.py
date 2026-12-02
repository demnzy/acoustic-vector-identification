from machine import I2S, Pin
import struct
import time

SCK_PIN = 26
WS_PIN = 25
SD_PIN = 33

SAMPLE_RATE = 8000
BITS_PER_SAMPLE = 16
CHANNELS = 1
CHUNK_BYTES = 1024


def make_wav_header(sample_rate, bits_per_sample, channels, num_data_bytes):
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + num_data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        num_data_bytes,
    )


def record_wav(filename="clip_10.wav", duration_s=10):
    bytes_per_sec = SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE // 8)
    total_bytes = bytes_per_sec * duration_s

    mic = I2S(
        0,
        sck=Pin(SCK_PIN),
        ws=Pin(WS_PIN),
        sd=Pin(SD_PIN),
        mode=I2S.RX,
        bits=BITS_PER_SAMPLE,
        format=I2S.MONO,
        rate=SAMPLE_RATE,
        ibuf=8192,
    )

    buf = bytearray(CHUNK_BYTES)

    try:
        # Discard initial ~250 ms I2S startup transient
        for _ in range(4):
            mic.readinto(buf)

        print("Recording %ds to %s at %d Hz..." % (duration_s, filename, SAMPLE_RATE))
        written = 0
        with open(filename, "wb") as f:
            f.write(make_wav_header(SAMPLE_RATE, BITS_PER_SAMPLE, CHANNELS, total_bytes))
            while written < total_bytes:
                n = mic.readinto(buf)
                if n > 0:
                    remaining = total_bytes - written
                    if n <= remaining:
                        f.write(buf[:n])
                        written += n
                    else:
                        f.write(buf[:remaining])
                        written += remaining

        print("Saved %s (%d bytes)" % (filename, written + 44))
    finally:
        mic.deinit()


if __name__ == "__main__":
    record_wav("clip_1.wav", duration_s=10)
