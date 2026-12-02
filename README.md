# Acoustic Vector Identification: Feature Pipeline & Baseline Model

Undergraduate research exploring acoustic identification of disease vectors from wingbeat frequency spectra to support future targeted monitoring and localized control.

- **Supervised by:** Dr. J. A. Bala
- **Author:** Oluwatobiloba Davies
- **Framework:** PyTorch & Signal Processing (`librosa`, `scipy`, `torchaudio`)
- **Status:** Proof-of-Concept Baseline (Aug. 2026 – Present)

---

## Overview

Existing mosquito vector control methods rely heavily on passive traps or broad, environmentally harmful chemical fogging. Optical and computer vision systems consistently struggle because disease vectors are tiny, fast-moving, and primarily active in darkness.

Acoustic identification bypasses visual constraints by capturing species-specific wingbeat frequency signatures. This repository establishes:
1. An automated acoustic feature-extraction pipeline combining **Mel-Frequency Cepstral Coefficients (MFCC)** and **spectral centroid statistics**.
2. A lightweight **PyTorch baseline classifier (`VectorNet`)** designed for low-power edge microcontrollers and field deployment.

---

## Dataset

We evaluate on acoustic wingbeat recordings from the public **Wingbeats** dataset (Fanioudakis et al. / Kaggle), recorded at 8,000 Hz mono (~0.625 seconds per recording).

Target species include 6 primary disease vectors:
- `Ae. aegypti` (Dengue, Zika, Yellow Fever)
- `Ae. albopictus` (Chikungunya, Dengue)
- `An. arabiensis` (Malaria)
- `An. gambiae` (Major African malaria vector)
- `C. pipiens` (West Nile Virus)
- `C. quinquefasciatus` (Lymphatic filariasis)

A curated, balanced sample of 2,400 recordings (400 per class) is pre-extracted in `data/processed/` for direct reproducibility.

---

## Feature Extraction Pipeline

The pipeline extracts a 48-dimensional representation per audio recording:

| Feature Group | Dim | Description |
|---|---|---|
| **MFCC Means** | 13 | Mean of 13 Mel-Frequency Cepstral Coefficients across time frames |
| **MFCC Stds** | 13 | Temporal variation / variance of cepstral envelope |
| **Delta MFCC Means** | 13 | First-order temporal derivatives (velocity) |
| **Spectral Centroid Stats** | 5 | Mean, standard deviation, median, min, max (captures fundamental wingbeat harmonic distribution) |
| **Spectral Rolloff** | 2 | 85% energy frequency distribution (mean, std) |
| **Zero Crossing Rate** | 2 | Mean and std of signal sign changes |

---

## Model Architecture (`VectorNet`)

To meet edge hardware constraints (e.g., STM32, ESP32, Raspberry Pi), the baseline model is intentionally kept lightweight:

```
Input (48 features)
  ├── Linear(48 -> 128) + BatchNorm1d + ReLU + Dropout(0.2)
  ├── Linear(128 -> 64)  + BatchNorm1d + ReLU + Dropout(0.2)
  └── Linear(64 -> 6)    (Logits over 6 mosquito species)
```

- **Trainable Parameters:** 15,302
- **Model Checkpoint Size:** ~68 KB float32 (fits within MCU SRAM/Flash)
- **Inference Latency:** < 1 ms on standard CPU

---

## Baseline Results

Evaluated on a held-out test split (15% stratified test set, 360 audio samples):

```
                     precision    recall  f1-score   support

        Ae. aegypti     0.6923    0.6000    0.6429        60
     Ae. albopictus     0.7538    0.8167    0.7840        60
     An. arabiensis     0.6481    0.5833    0.6140        60
        An. gambiae     0.6923    0.7500    0.7200        60
         C. pipiens     0.7463    0.8333    0.7874        60
C. quinquefasciatus     0.8947    0.8500    0.8718        60

           accuracy                         0.7389       360
          macro avg     0.7379    0.7389    0.7367       360
       weighted avg     0.7379    0.7389    0.7367       360
```

- **Baseline Test Accuracy:** **73.89%** across 6 species (vs. 16.67% random baseline).
- **Confusion Matrix:** Saved at `reports/confusion_matrix.png`.

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/demnzy/acoustic-vector-identification.git
cd acoustic-vector-identification
pip install -r requirements.txt
```

### 2. Feature Extraction (Optional if using processed data)

To extract features directly from a raw Wingbeats zip archive:

```bash
python src/features.py --archive "path/to/archive (3).zip" --samples-per-class 400
```

### 3. Training the PyTorch Baseline

```bash
python src/train.py --epochs 40 --batch-size 32 --lr 0.001
```

### 4. Evaluation & Reports

```bash
python src/evaluate.py
```

### 5. Model v2 Training, Quantization & ESP32 Deployment

```bash
# Build 28,000-clip 7-class dataset (6 mosquito species + Background)
python src/build_v2_dataset.py --samples-per-class 4000

# Train VectorNet v2 (48 -> 128 -> 96 -> 7)
python src/train_v2.py --epochs 60

# Verify plain-NumPy DSP against librosa across all 2,400 baseline clips
python deployment/verify_dsp.py

# Export sparse DSP tables (~12.3 KB) and per-channel INT8 weights (~21.4 KB)
python deployment/export_dsp_tables.py
python deployment/export_micropython.py

# Optional: TFLite flatbuffer + Arduino C header export & serial benchmark
python deployment/export_tflite.py
python deployment/benchmark_esp32.py --port COM10 --held-out-test --save-report reports/esp32_hardware_benchmark.txt
```

---

## ESP32 Hardware Deployment & v2 Results

### Model Progression (Held-Out Clean Test Splits)

| Model | Dataset | Classes | Weight Size | 6-Species Acc | Overall Test Acc | Background Rejection |
|---|---|---|---|---|---|---|
| **VectorNet v1** (`48->128->64->6`) | 2,400 clips | 6 | 60.3 KB (FP32) | 74.17% ($N=360$) | 74.17% | N/A |
| **VectorNet v2** (`48->128->96->7`) | 28,000 clips | 7 (+Background) | **21.4 KB (INT8)** | **78.61%** ($N=3,600$) | **81.48%** ($N=4,200$) | **98.67%** (99.25% F1) |

### On-Chip ESP32 Benchmarks

| Component / Runtime | Artifact | Latency (ESP32) | Parity vs PC | Notes |
|---|---|---|---|---|
| **On-Chip DSP (`ulab`)** | `dsp.py` + `dsp_tables.bin` (12.3 KB) | ~4.6 s / 0.625 s clip | Max diff `4.3e-4` | 505 sparse Mel weights, zero `librosa` |
| **VectorNet v2 (`ulab` INT8)** | `vectornet_ulab.py` + `vectornet_weights.bin` (21.4 KB) | **14.0 ms** | **99.80%** (1,000 clips) | 121 KB free SRAM with DSP loaded |
| **VectorNet v1 (`MicroTFLite` C++)** | `model.tflite` / `model.h` (60.7 KB) | **3.08 ms** | Exact (`< 1e-4`) | 46% Flash, 13% RAM |
| **VectorNet v1 (Pure MicroPython)** | `main.py` (FP32) | 310.3 ms | 360/360 (100.0%) | Max diff `2.8e-5` |

Live standalone inference runs directly on the ESP32 with an **INMP441** I2S MEMS microphone (`SCK=26`, `WS=25`, `SD=33`, `8 kHz` mono) via `firmware/micropython/live_classifier.py`. Full per-class reports are in `reports/v2_classification_report.txt` and `reports/esp32_hardware_benchmark.txt`.

---

## Repository Structure

```
acoustic-vector-identification/
├── data/
│   ├── processed/
│   │   ├── features.csv                    # v1 48-dim feature table (2,400 clips)
│   │   ├── features.npz                    # v1 compressed dataset
│   │   └── features_v2.npz                 # v2 7-class dataset (28,000 clips)
│   └── README.md
├── deployment/
│   ├── benchmark_esp32.py                  # Serial hardware benchmark against PyTorch
│   ├── export_dsp_tables.py                # Sparse Mel + Hann + DCT table exporter
│   ├── export_micropython.py               # Per-channel INT8 weight exporter (VNQ8)
│   ├── export_tflite.py                    # PyTorch -> TFLite flatbuffer + Arduino header
│   └── verify_dsp.py                       # Plain-NumPy DSP parity verification
├── docs/
│   ├── Meta Analysis Table - Oluwatobiloba Davies.pdf
│   └── VectorSonic AI Problem Statement - Oluwatobiloba Davies.pdf
├── firmware/
│   ├── arduino/
│   │   └── esp32_insect_classifier/
│   │       ├── esp32_insect_classifier.ino # MicroTFLite ESP32 sketch
│   │       └── model.h                     # Baked TFLite model + scaler constants
│   └── micropython/
│       ├── dsp.py                          # On-chip 48-feature extraction (ulab)
│       ├── dsp_tables.bin                  # Precomputed sparse DSP tables (12.3 KB)
│       ├── live_classifier.py              # Standalone INMP441 -> DSP -> VectorNet runner
│       ├── main.py                         # Serial-streaming VectorNet runner
│       ├── record_wav.py                   # INMP441 8 kHz WAV recorder
│       ├── test_dsp.py                     # On-chip DSP verification script
│       ├── vectornet_ulab.py               # INT8 ulab VectorNet inference module
│       └── vectornet_weights.bin           # Quantized INT8 v2 weights (21.4 KB)
├── models/
│   ├── baseline_model.pth                  # v1 PyTorch checkpoint
│   ├── label_map.json                      # v1 class index map
│   ├── model.tflite                        # v1 float32 TFLite flatbuffer
│   ├── scaler_params.json                  # v1 normalization statistics
│   ├── v2_label_map.json                   # v2 7-class index map
│   ├── v2_model.pth                        # v2 PyTorch checkpoint
│   └── v2_scaler_params.json               # v2 normalization statistics
├── reports/
│   ├── classification_report.txt           # v1 PyTorch test metrics
│   ├── confusion_matrix.png                # v1 confusion matrix plot
│   ├── esp32_hardware_benchmark.txt        # v1 360-sample ESP32 benchmark
│   └── v2_classification_report.txt        # v2 4,200-sample test metrics
├── src/
│   ├── __init__.py
│   ├── build_v2_dataset.py                 # 28,000-clip v2 dataset builder
│   ├── dataset.py                          # Dataset splits & DataLoader
│   ├── dsp_reference.py                    # Plain-NumPy 48-feature DSP reference
│   ├── evaluate.py                         # Test set evaluation & confusion matrix
│   ├── features.py                         # Original librosa extraction pipeline
│   ├── model.py                            # VectorNet PyTorch architecture
│   ├── train.py                            # v1 training script
│   └── train_v2.py                         # v2 training script (7 classes)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Ongoing & Future Work

- **DSP Latency Optimization:** Port the Mel filterbank and rolloff loops to C / ESP-IDF (`esp-dsp`) to bring on-chip feature extraction under 200 ms.
- **Spectrogram CNN (v3):** Evaluate a compact depthwise-separable 2D-CNN on Mel-spectrogram frames to further separate sibling *Anopheles* species (*An. arabiensis* vs *An. gambiae*).
- **Field Acoustic Validation:** Collect live mosquito recordings with upgraded I2S MEMS sensors (`ICS-43434`) to measure optical-to-acoustic domain shift and fine-tune on real field audio.
