# Wi-Fi CSI Human Activity Recognition (HAR)

Real-time human activity recognition using ESP32 CSI data, STAR-style preprocessing, and a Random Forest classifier, with a FastAPI + SSE live dashboard.

## Overview

This project classifies 5 activities from Wi-Fi CSI streams:

- empty
- standing
- walking
- jumping
- squats

The workflow has two major parts:

1. **Offline training** (`train_ml_har.py`)
   - Parses CSI arrays from CSV files
   - Converts real/imaginary pairs to amplitude
   - Applies preprocessing (median + Butterworth low-pass)
   - Builds sliding windows
   - Extracts time/frequency/motion features
   - Trains and evaluates Random Forest with leakage-safe grouped split
   - Saves model and plots under `artifacts_ml/`

2. **Live inference + dashboard** (`serial_test.py` + `index.html`)
   - Reads CSI packets from ESP32 serial stream
   - Runs inference continuously (RF mode)
   - Applies temporal smoothing and rule-assist thresholds
   - Streams predictions via FastAPI SSE (`/stream`)
   - Visualizes output in browser dashboard

## Dataset Layout

Expected folder structure:

```text
data/
  empty/*.csv
  jumping/*.csv
  squats/*.csv
  standing/*.csv
  walking/*.csv
```

Each CSV should contain a `data` column with CSI values (interleaved real/imag format).

## Preprocessing and Features

### Training pipeline

- Median filter (`window=5`)
- 8th-order Butterworth low-pass filtering
- Subcarrier masking (configurable)
- Sliding windows (default: `window_size=250`, `step_size=25`)
- PCA projection (saved with model artifacts)
- Per-window feature extraction:
  - time-domain stats (mean/std/var/range/skew/kurtosis)
  - motion score from temporal derivatives
  - spectral features (dominant frequency, energy, entropy, band ratios)

### Live pipeline

- Same core preprocessing logic is mirrored in inference
- Rule-assist layer adjusts static vs dynamic misclassifications using motion/cadence thresholds
- Optional confidence gate for console logging (`print only if confidence >= 0.75`)

## Installation

### Prerequisites

- Python 3.10+
- ESP32 CSI sender/receiver setup
- Windows or Linux shell

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Random Forest model

Default training command:

```bash
python train_ml_har.py
```

Useful options:

```bash
python train_ml_har.py \
  --data-dir data \
  --artifacts-dir artifacts_ml \
  --window-size 250 \
  --step-size 25 \
  --sampling-rate 102.0 \
  --median-window-size 5 \
  --butter-cutoff-hz 10.0 \
  --pca-components 6 \
  --split-mode group \
  --val-size 0.2 \
  --max-trees 300 \
  --tree-step 10
```

Notes:

- `--split-mode group` is the recommended leakage-safe setting (file-level split).
- Avoid concatenating separate sessions into a single CSV when using sliding windows.

## Run live dashboard

### Quick launch (Windows)

- Mock mode:

```bat
run_dashboard.bat
```

- Live serial mode:

```bat
run_dashboard_live.bat
```

### Manual launch

Backend (live RF inference):

```bash
python serial_test.py \
  --port COM16 \
  --baud 921600 \
  --inference-mode rf \
  --dynamic-motion-threshold 0.14 \
  --static-motion-threshold 0.07 \
  --squat-min-conf 0.50 \
  --squat-margin 0.10 \
  --switch-confidence 0.62 \
  --switch-persistence 3 \
  --verbose-live
```

Frontend:

```bash
python -m http.server 5500
```

Open:

- Dashboard: `http://127.0.0.1:5500/index.html`
- API root: `http://127.0.0.1:8000/`
- SSE stream: `http://127.0.0.1:8000/stream`

## Outputs and Artifacts

Generated in `artifacts_ml/`:

- `rf_har_model.joblib` (Random Forest model)
- `rf_feature_scaler.joblib` (feature scaler)
- `rf_pca_transformer.joblib` (PCA transformer)
- `rf_label_encoder.joblib` (label encoder)
- `training_curves_rf.png`
- `confusion_matrix_rf.png`
- `feature_importance_rf.png`
- `classification_report_rf.txt`
- `rf_meta.json`

## Example Current Results

From latest saved report:

- Validation Accuracy: **0.9124**
- Validation support: 4931 windows

(Results vary with split seed, dataset composition, and threshold settings.)

## Main Files

- `train_ml_har.py`: offline training + evaluation + artifact export
- `serial_test.py`: FastAPI backend, serial parser, live inference logic
- `preprocess_star_pipeline.py`: CSI preprocessing primitives
- `index.html`: live visualization dashboard
- `calibrate_rf_live_thresholds.py`: helper script for threshold tuning
- `run_dashboard.bat` / `run_dashboard_live.bat`: launch scripts

## Troubleshooting

- **No serial data**: verify COM port and baud (`--port`, `--baud`).
- **Frontend opens but no updates**: ensure backend is running on `127.0.0.1:8000`.
- **Model not found**: retrain first to regenerate `artifacts_ml/*.joblib`.
- **Very high train accuracy**: common in RF; focus on leakage-safe validation metrics.

## License

Use the repository's chosen license (add `LICENSE` file if needed).
