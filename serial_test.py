"""
Real-time HAR backend with FastAPI + SSE.
- Reads ESP32 CSI packets from serial.
- Runs model inference in a background thread.
- Streams latest predictions at /stream every 500ms.
"""

import argparse
import ast
import csv
import json
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import serial
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from serial.tools import list_ports

try:
    import tensorflow as tf
except Exception:
    tf = None

from preprocess_star_pipeline import (
    csi_to_amplitude,
    apply_median_filter,
    apply_butterworth_lowpass,
    apply_emd_remove_high_freq,
    minmax_normalize,
    select_first_subcarriers,
)

MODEL_PATH = Path("artifacts/har_cnn_gru.h5")
LABELS_PATH = Path("artifacts/labels.json")
RF_MODEL_PATH = Path("artifacts_ml/rf_har_model.joblib")
RF_SCALER_PATH = Path("artifacts_ml/rf_feature_scaler.joblib")
RF_PCA_PATH = Path("artifacts_ml/rf_pca_transformer.joblib")
RF_LABEL_ENCODER_PATH = Path("artifacts_ml/rf_label_encoder.joblib")
RF_META_PATH = Path("artifacts_ml/rf_meta.json")
DEFAULT_SERIAL_PORT = "COM16"
DEFAULT_BAUD = 921600
DEFAULT_TIMEOUT = 0.2
STREAM_INTERVAL_SEC = 0.5

DISPLAY_KEYS = ["Empty", "Walking", "Standing", "Jumping", "squat"]
NUMBER_REGEX = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class SharedState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload = {
            "activity": "Empty",
            "confidence": 1.0,
            "probabilities": {k: 0.0 for k in DISPLAY_KEYS},
            "rssi": -55,
            "snr": 28,
            "latency_ms": 0.0,
            "connected": False,
            "port": DEFAULT_SERIAL_PORT,
            "model_path": str(RF_MODEL_PATH if RF_MODEL_PATH.exists() else MODEL_PATH),
            "ts": time.time(),
        }
        self._payload["probabilities"]["Empty"] = 1.0

    def set(self, payload: Dict) -> None:
        with self._lock:
            self._payload = payload

    def get(self) -> Dict:
        with self._lock:
            return dict(self._payload)


state = SharedState()
runtime_cfg: Dict = {
    "port": DEFAULT_SERIAL_PORT,
    "baud": DEFAULT_BAUD,
    "timeout": DEFAULT_TIMEOUT,
    "skip_emd": False,
    "mock": False,
    "vote_window": 4,
    "switch_confidence": 0.60,
    "switch_persistence": 2,
    "rule_assist": True,
    "print_live": True,
    "verbose_live": False,
    "squat_min_conf": 0.55,
    "squat_margin": 0.15,
    "dynamic_motion_threshold": 0.18,
    "static_motion_threshold": 0.09,
    "inference_mode": "auto",
    "rf_model_dir": "artifacts_ml",
}


def parse_args():
    parser = argparse.ArgumentParser(description="HAR FastAPI SSE backend")
    parser.add_argument("--port", type=str, default=DEFAULT_SERIAL_PORT, help="Serial port (e.g., COM16)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Serial read timeout")
    parser.add_argument("--skip-emd", action="store_true", help="Skip EMD in live inference")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="FastAPI host")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port")
    parser.add_argument("--mock", action="store_true", help="Run mock activity stream without serial device")
    parser.add_argument("--vote-window", type=int, default=7, help="Majority vote window size for stable class output")
    parser.add_argument("--switch-confidence", type=float, default=0.60, help="Minimum confidence to allow class switch")
    parser.add_argument("--switch-persistence", type=int, default=2, help="Consecutive accepted windows required before switching class")
    parser.add_argument("--no-rule-assist", action="store_true", help="Disable lightweight motion/cadence rule correction")
    parser.add_argument("--no-print-live", action="store_true", help="Disable live prediction logs in terminal")
    parser.add_argument("--verbose-live", action="store_true", help="Print detailed live logs (top2, motion, wait stats)")
    parser.add_argument("--squat-min-conf", type=float, default=0.55, help="Minimum squat probability to accept squat as final activity")
    parser.add_argument("--squat-margin", type=float, default=0.15, help="Required squat-vs-next probability margin to keep squat")
    parser.add_argument("--dynamic-motion-threshold", type=float, default=0.18, help="Motion threshold to switch static classes toward dynamic")
    parser.add_argument("--static-motion-threshold", type=float, default=0.09, help="Motion threshold to switch dynamic classes toward static")
    parser.add_argument("--inference-mode", type=str, default="auto", choices=["auto", "rf", "dl"], help="Inference backend mode")
    parser.add_argument("--rf-model-dir", type=str, default="artifacts_ml", help="Directory containing RF model artifacts")
    return parser.parse_args()


def choose_port(preferred: str) -> Optional[str]:
    ports = [p.device for p in list_ports.comports()]
    if preferred in ports:
        return preferred
    return ports[0] if ports else None


def _parse_data_array(data_field):
    if isinstance(data_field, list):
        return np.asarray(data_field, dtype=np.float32)

    if isinstance(data_field, str):
        text = data_field.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None

        if isinstance(parsed, list):
            try:
                return np.asarray(parsed, dtype=np.float32)
            except Exception:
                return None

        matches = NUMBER_REGEX.findall(text)
        if matches:
            return np.asarray([float(x) for x in matches], dtype=np.float32)

    return None


def parse_serial_packet(line: str) -> Optional[Dict]:
    text = line.strip()
    if not text:
        return None

    # dict/json packet
    packet = None
    try:
        packet = json.loads(text)
    except Exception:
        try:
            packet = ast.literal_eval(text)
        except Exception:
            packet = None

    if isinstance(packet, dict):
        packet_type = str(packet.get("type", "")).upper()
        if packet_type and packet_type != "CSI_DATA":
            return None

        csi = _parse_data_array(packet.get("data"))
        if csi is None:
            return None

        rssi = int(packet.get("rssi", -55))
        noise_floor = int(packet.get("noise_floor", -95))
        return {"csi": csi, "rssi": rssi, "snr": int(rssi - noise_floor)}

    # CSV row packet from ESP32 log
    try:
        row = next(csv.reader([text]))
    except Exception:
        row = None

    if row and len(row) >= 25 and row[0] == "CSI_DATA":
        csi = _parse_data_array(row[-1])
        if csi is None:
            return None
        try:
            rssi = int(row[3])
        except Exception:
            rssi = -55
        try:
            noise_floor = int(row[15])
        except Exception:
            noise_floor = -95
        return {"csi": csi, "rssi": rssi, "snr": int(rssi - noise_floor)}

    # fallback: extract bracket list
    left = text.find("[")
    right = text.rfind("]")
    if left != -1 and right != -1 and right > left:
        csi = _parse_data_array(text[left:right + 1])
        if csi is not None:
            return {"csi": csi, "rssi": -55, "snr": 28}

    return None


def preprocess_live_window(
    raw_window: np.ndarray,
    *,
    median_window_size: int,
    butter_cutoff_hz: float,
    sampling_rate_hz: float,
    emd_remove_first_imfs: int,
    keep_subcarriers: int,
    skip_emd: bool,
) -> np.ndarray:
    amp = csi_to_amplitude(raw_window, assume_real_imag_pairs=True)
    med = apply_median_filter(amp, window_size=median_window_size)
    low = apply_butterworth_lowpass(med, cutoff_hz=butter_cutoff_hz, fs_hz=sampling_rate_hz, order=8)
    if skip_emd or emd_remove_first_imfs <= 0:
        signal = low
    else:
        signal = apply_emd_remove_high_freq(low, remove_first_imfs=emd_remove_first_imfs)
    norm = minmax_normalize(signal)
    return select_first_subcarriers(norm, n_subcarriers=keep_subcarriers)


def standardize_live_window(window_t_f: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Per-window z-score across time for each feature/subcarrier.
    Input/output shape: (time_steps, features)
    """
    mean = window_t_f.mean(axis=0, keepdims=True)
    std = window_t_f.std(axis=0, keepdims=True)
    std = np.maximum(std, eps)
    return (window_t_f - mean) / std


def build_subcarrier_mask(n_subcarriers: int, drop_start: int, drop_end: int) -> np.ndarray:
    mask = np.ones(n_subcarriers, dtype=bool)
    s = max(0, int(drop_start))
    e = min(n_subcarriers - 1, int(drop_end))
    if s <= e:
        mask[s : e + 1] = False
    return mask


def safe_skew(x: np.ndarray, axis: int) -> np.ndarray:
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = (x - mean) / std
    return np.mean(z**3, axis=axis)


def safe_kurtosis(x: np.ndarray, axis: int) -> np.ndarray:
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = (x - mean) / std
    return np.mean(z**4, axis=axis) - 3.0


def spectral_features(signal_1d: np.ndarray, fs_hz: float) -> tuple[float, float, float]:
    if signal_1d.size < 4:
        return 0.0, 0.0, 0.0

    x = signal_1d - float(np.mean(signal_1d))
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)

    band = (freqs >= 0.2) & (freqs <= 10.0)
    if not np.any(band):
        return 0.0, 0.0, 0.0

    band_spec = spectrum[band]
    band_freqs = freqs[band]
    if np.all(band_spec <= 0):
        return 0.0, 0.0, 0.0

    dom_idx = int(np.argmax(band_spec))
    dom_freq = float(band_freqs[dom_idx])
    energy = float(np.sum(band_spec**2) / max(1, band_spec.size))
    p = band_spec / (np.sum(band_spec) + 1e-12)
    entropy = float(-np.sum(p * np.log2(p + 1e-12)))
    return dom_freq, energy, entropy


def band_energy_ratios(signal_1d: np.ndarray, fs_hz: float) -> tuple[float, float, float]:
    if signal_1d.size < 4:
        return 0.0, 0.0, 0.0

    x = signal_1d - float(np.mean(signal_1d))
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
    total = float(np.sum(spectrum))
    if total <= 1e-12:
        return 0.0, 0.0, 0.0

    low = float(np.sum(spectrum[(freqs >= 0.2) & (freqs < 1.2)])) / total
    mid = float(np.sum(spectrum[(freqs >= 1.2) & (freqs < 3.0)])) / total
    high = float(np.sum(spectrum[(freqs >= 3.0) & (freqs <= 8.0)])) / total
    return low, mid, high


def extract_rf_window_features(window_t_f: np.ndarray, fs_hz: float) -> np.ndarray:
    mean_f = np.mean(window_t_f, axis=0)
    std_f = np.std(window_t_f, axis=0)
    var_f = np.var(window_t_f, axis=0)
    min_f = np.min(window_t_f, axis=0)
    max_f = np.max(window_t_f, axis=0)
    ptp_f = max_f - min_f
    skew_f = safe_skew(window_t_f, axis=0)
    kurt_f = safe_kurtosis(window_t_f, axis=0)

    dt = np.diff(window_t_f, axis=0)
    motion_f = np.mean(np.abs(dt), axis=0) if dt.size else np.zeros(window_t_f.shape[1], dtype=np.float32)

    avg_signal = np.mean(window_t_f, axis=1)
    dom_freq, spec_energy, spec_entropy = spectral_features(avg_signal, fs_hz=fs_hz)
    band_low, band_mid, band_high = band_energy_ratios(avg_signal, fs_hz=fs_hz)

    avg_dt = np.diff(avg_signal)
    avg_dt_abs = np.abs(avg_dt) if avg_dt.size else np.array([0.0], dtype=np.float32)
    p95_abs_dt = float(np.percentile(avg_dt_abs, 95))
    p99_abs_dt = float(np.percentile(avg_dt_abs, 99))
    max_abs_dt = float(np.max(avg_dt_abs))
    mean_abs_dt = float(np.mean(avg_dt_abs))
    burst_ratio = p95_abs_dt / (mean_abs_dt + 1e-6)

    rms = float(np.sqrt(np.mean(avg_signal**2)))
    crest_factor = float(np.max(np.abs(avg_signal)) / (rms + 1e-6))
    amp_p10 = float(np.percentile(avg_signal, 10))
    amp_p90 = float(np.percentile(avg_signal, 90))
    amp_iqr = float(np.percentile(avg_signal, 75) - np.percentile(avg_signal, 25))
    amp_range_ratio = (amp_p90 - amp_p10) / (abs(float(np.median(avg_signal))) + 1e-6)

    global_stats = np.array(
        [
            float(np.mean(avg_signal)),
            float(np.std(avg_signal)),
            float(np.var(avg_signal)),
            float(np.max(avg_signal) - np.min(avg_signal)),
            float(np.mean(np.abs(np.diff(avg_signal)))) if avg_signal.size > 1 else 0.0,
            dom_freq,
            spec_energy,
            spec_entropy,
            band_low,
            band_mid,
            band_high,
            p95_abs_dt,
            p99_abs_dt,
            max_abs_dt,
            mean_abs_dt,
            burst_ratio,
            crest_factor,
            amp_iqr,
            amp_range_ratio,
        ],
        dtype=np.float32,
    )

    return np.concatenate([mean_f, std_f, var_f, ptp_f, skew_f, kurt_f, motion_f, global_stats], axis=0).astype(np.float32)


def preprocess_rf_window(
    raw_window: np.ndarray,
    drop_start: int,
    drop_end: int,
    median_window_size: int,
    butter_cutoff_hz: float,
    sampling_rate_hz: float,
) -> np.ndarray:
    amp = csi_to_amplitude(raw_window, assume_real_imag_pairs=True)
    amp = apply_median_filter(amp, window_size=median_window_size)
    amp = apply_butterworth_lowpass(amp, cutoff_hz=butter_cutoff_hz, fs_hz=sampling_rate_hz, order=8)
    mask = build_subcarrier_mask(amp.shape[1], drop_start=drop_start, drop_end=drop_end)
    return amp[:, mask]


def to_display_label(raw_label: str) -> str:
    name = raw_label.strip().lower()
    mapping = {
        "empty": "Empty",
        "walking": "Walking",
        "standing": "Standing",
        "jumping": "Jumping",
        "falling": "Jumping",
        "squat": "squat",
        "squats": "squat",
    }
    return mapping.get(name, raw_label.title())


def build_probabilities(probs: np.ndarray, labels: list[str]) -> Dict[str, float]:
    out = {k: 0.0 for k in DISPLAY_KEYS}
    for idx, label in enumerate(labels):
        key = to_display_label(label)
        if key in out:
            out[key] = float(probs[idx])
    total = sum(out.values())
    if total > 0:
        out = {k: float(v / total) for k, v in out.items()}
    return out


def majority_label(history: deque[str], fallback: str) -> str:
    if not history:
        return fallback

    counts: Dict[str, int] = {}
    for item in history:
        counts[item] = counts.get(item, 0) + 1

    max_count = max(counts.values())
    candidates = [k for k, v in counts.items() if v == max_count]
    if len(candidates) == 1:
        return candidates[0]

    # Tie-breaker: most recent among tied labels.
    for item in reversed(history):
        if item in candidates:
            return item

    return fallback


def compute_motion_score(raw_window: np.ndarray) -> float:
    if raw_window.shape[0] < 2:
        return 0.0
    dt = np.diff(raw_window, axis=0)
    return float(np.mean(np.abs(dt)))


def compute_dominant_freq_hz(processed_window: np.ndarray, fs_hz: float) -> float:
    """
    Estimate dominant cadence frequency from averaged processed subcarrier signal.
    processed_window shape: (time_steps, features)
    """
    if processed_window.shape[0] < 4:
        return 0.0

    x = np.mean(processed_window, axis=1)
    x = x - np.mean(x)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / fs_hz)

    band_mask = (freqs >= 0.5) & (freqs <= 5.0)
    if not np.any(band_mask):
        return 0.0

    band_spec = spectrum[band_mask]
    band_freqs = freqs[band_mask]
    idx = int(np.argmax(band_spec))
    return float(band_freqs[idx])


def apply_rule_assist(activity: str, prob_map: Dict[str, float], motion_score: float, dom_freq_hz: float) -> str:
    static_labels = ["Empty", "Standing"]
    dynamic_labels = ["Walking", "Jumping", "squat"]

    dynamic_score = max(prob_map.get(k, 0.0) for k in dynamic_labels)
    static_score = max(prob_map.get(k, 0.0) for k in static_labels)

    # Static-vs-dynamic correction using temporal motion intensity.
    dynamic_motion_threshold = float(runtime_cfg.get("dynamic_motion_threshold", 0.18))
    static_motion_threshold = float(runtime_cfg.get("static_motion_threshold", 0.09))

    if activity in static_labels and motion_score >= dynamic_motion_threshold and dynamic_score >= 0.35:
        return max(dynamic_labels, key=lambda k: prob_map.get(k, 0.0))

    if activity in dynamic_labels and motion_score <= static_motion_threshold and static_score >= 0.35:
        return max(static_labels, key=lambda k: prob_map.get(k, 0.0))

    # Walking-vs-jumping correction using cadence.
    if activity == "Walking" and dom_freq_hz >= 2.6 and prob_map.get("Jumping", 0.0) >= 0.25:
        return "Jumping"

    if activity == "Jumping" and dom_freq_hz <= 2.1 and prob_map.get("Walking", 0.0) >= 0.25:
        return "Walking"

    # Squat overprediction guard: accept squat only if confidence + margin are strong.
    if activity == "squat":
        squat_prob = float(prob_map.get("squat", 0.0))
        others = [(k, float(v)) for k, v in prob_map.items() if k != "squat"]
        next_label, next_prob = max(others, key=lambda x: x[1]) if others else ("squat", 0.0)

        min_conf = float(runtime_cfg.get("squat_min_conf", 0.55))
        min_margin = float(runtime_cfg.get("squat_margin", 0.15))

        if squat_prob < min_conf or (squat_prob - next_prob) < min_margin:
            return next_label

    return activity


def print_live_result(payload: Dict, *, detailed: bool = False) -> None:
    ts = time.strftime("%H:%M:%S")
    conf = float(payload.get("confidence", 0.0))

    if conf < 0.75:
        return

    if not detailed:
        print(
            f"[{ts}] final_activity={payload.get('activity')} confidence={conf:.2f} ({conf * 100.0:.1f}%)",
            flush=True,
        )
        return

    probs = payload.get("probabilities", {})
    top2 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
    top2_text = " | ".join([f"{name}:{score:.2f}" for name, score in top2])
    print(
        (
            f"[{ts}] act={payload.get('activity')} conf={conf:.2f} "
            f"rssi={payload.get('rssi')} snr={payload.get('snr')} "
            f"motion={float(payload.get('motion_score', 0.0)):.2f} "
            f"freq={float(payload.get('dominant_freq_hz', 0.0)):.2f}Hz "
            f"lat={float(payload.get('latency_ms', 0.0)):.1f}ms top2=[{top2_text}]"
        ),
        flush=True,
    )


def mock_loop() -> None:
    ordered_sequence = [
        "Empty", "Standing", "Walking", "Jumping", "squat",
        "Standing", "Jumping", "Walking", "squat", "Empty",
    ]

    steps_per_activity = max(1, int(round(12.0 / STREAM_INTERVAL_SEC)))
    global_step = 0

    telemetry_targets = {
        "Empty": (-61.0, 29.0, 2.8),
        "Standing": (-59.0, 27.0, 3.0),
        "Walking": (-56.0, 24.0, 3.8),
        "Jumping": (-54.0, 22.0, 4.4),
        "squat": (-55.0, 23.0, 4.0),
    }

    while True:
        for activity in ordered_sequence:
            rssi_target, snr_target, lat_target = telemetry_targets[activity]

            for local_step in range(steps_per_activity):
                base = {k: 0.025 for k in DISPLAY_KEYS}
                base[activity] = 0.9
                confidence = base[activity]

                phase = (global_step + local_step) * 0.25
                rssi = int(round(rssi_target + 1.5 * np.sin(phase)))
                snr = int(round(snr_target + 1.2 * np.cos(phase * 0.9)))
                latency_ms = float(round(lat_target + 0.35 * (1 + np.sin(phase * 1.2)), 3))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": base,
                    "rssi": rssi,
                    "snr": snr,
                    "latency_ms": latency_ms,
                    "port": str(runtime_cfg.get("port", "COM16")),
                    "model_path": str(MODEL_PATH),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True)):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))

                time.sleep(STREAM_INTERVAL_SEC)
            global_step += steps_per_activity


def _resolve_inference_mode() -> str:
    mode = str(runtime_cfg.get("inference_mode", "auto")).lower()
    if mode in {"rf", "dl"}:
        return mode

    rf_model_dir = Path(str(runtime_cfg.get("rf_model_dir", "artifacts_ml")))
    rf_ready = all(
        (rf_model_dir / name).exists()
        for name in [
            "rf_har_model.joblib",
            "rf_feature_scaler.joblib",
            "rf_pca_transformer.joblib",
            "rf_label_encoder.joblib",
            "rf_meta.json",
        ]
    )
    return "rf" if rf_ready else "dl"


def inference_loop() -> None:
    if bool(runtime_cfg.get("mock", False)):
        mock_loop()
        return

    mode = _resolve_inference_mode()
    if mode == "rf":
        inference_loop_rf()
        return
    inference_loop_dl()


def inference_loop_dl() -> None:
    if tf is None:
        print("[ERROR] TensorFlow is not available for DL mode.", flush=True)
        return

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    labels = meta.get("labels", ["empty", "walking", "standing", "falling", "squat"])
    window_size = int(meta.get("window_size", 450))
    step_size = int(meta.get("step_size", 15))
    expected_raw_features = int(meta.get("expected_raw_features", 128))
    expected_features = int(meta.get("num_features", 49))

    median_window_size = int(meta.get("median_window_size", 5))
    butter_cutoff_hz = float(meta.get("butter_cutoff_hz", 10.0))
    sampling_rate_hz = float(meta.get("sampling_rate_hz", 100.0))
    emd_remove_first_imfs = int(meta.get("emd_remove_first_imfs", 2))
    keep_subcarriers = int(meta.get("keep_subcarriers", expected_features))

    port = choose_port(runtime_cfg["port"])
    if port is None:
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    print(
        f"[INFO] Live inference started on {port} | baud={int(runtime_cfg['baud'])} | "
        f"window={window_size} step={step_size} expected_raw_features={expected_raw_features}",
        flush=True,
    )

    buffer = deque(maxlen=window_size)
    sample_count = 0
    parsed_count = 0
    dropped_parse = 0
    dropped_len = 0
    last_status_ts = time.time()

    vote_window = max(1, int(runtime_cfg.get("vote_window", 7)))
    switch_confidence = float(runtime_cfg.get("switch_confidence", 0.60))
    switch_persistence = max(1, int(runtime_cfg.get("switch_persistence", 2)))

    pred_history: deque[str] = deque(maxlen=vote_window)
    stable_activity = "Empty"
    pending_activity: Optional[str] = None
    pending_count = 0

    try:
        with serial.Serial(port, int(runtime_cfg["baud"]), timeout=float(runtime_cfg["timeout"])) as ser:
            while True:
                raw = ser.readline()
                if not raw:
                    continue

                packet = parse_serial_packet(raw.decode(errors="ignore"))
                if packet is None:
                    dropped_parse += 1
                    continue

                csi = packet["csi"]
                if csi.shape[0] != expected_raw_features:
                    dropped_len += 1
                    continue

                buffer.append(csi)
                sample_count += 1
                parsed_count += 1

                now = time.time()
                if (
                    now - last_status_ts >= 2.0
                    and bool(runtime_cfg.get("print_live", True))
                    and bool(runtime_cfg.get("verbose_live", False))
                ):
                    print(
                        f"[WAIT] parsed={parsed_count} buffer={len(buffer)}/{window_size} "
                        f"drop_parse={dropped_parse} drop_len={dropped_len}",
                        flush=True,
                    )
                    last_status_ts = now

                if len(buffer) < window_size or sample_count % step_size != 0:
                    continue

                raw_window = np.asarray(buffer, dtype=np.float64)
                motion_score = compute_motion_score(raw_window)

                start = time.perf_counter()
                processed = preprocess_live_window(
                    raw_window,
                    median_window_size=median_window_size,
                    butter_cutoff_hz=butter_cutoff_hz,
                    sampling_rate_hz=sampling_rate_hz,
                    emd_remove_first_imfs=emd_remove_first_imfs,
                    keep_subcarriers=keep_subcarriers,
                    skip_emd=bool(runtime_cfg["skip_emd"]),
                )
                if processed.shape[1] != expected_features:
                    continue

                processed = standardize_live_window(processed)
                dominant_freq_hz = compute_dominant_freq_hz(processed, fs_hz=sampling_rate_hz)

                probs = model.predict(processed[np.newaxis, ...], verbose=0)[0]
                latency_ms = (time.perf_counter() - start) * 1000.0
                prob_map = build_probabilities(probs, labels)

                raw_activity = max(prob_map, key=prob_map.get)
                raw_confidence = float(prob_map[raw_activity])

                pred_history.append(raw_activity)
                voted_activity = majority_label(pred_history, fallback=raw_activity)

                if raw_confidence < switch_confidence:
                    candidate_activity = stable_activity
                else:
                    candidate_activity = voted_activity

                if candidate_activity != stable_activity:
                    if pending_activity == candidate_activity:
                        pending_count += 1
                    else:
                        pending_activity = candidate_activity
                        pending_count = 1

                    if pending_count >= switch_persistence:
                        stable_activity = candidate_activity
                        pending_activity = None
                        pending_count = 0
                else:
                    pending_activity = None
                    pending_count = 0

                activity = stable_activity
                if bool(runtime_cfg.get("rule_assist", True)):
                    activity = apply_rule_assist(activity, prob_map, motion_score, dominant_freq_hz)
                confidence = float(prob_map.get(activity, raw_confidence))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": prob_map,
                    "rssi": int(packet.get("rssi", -55)),
                    "snr": int(packet.get("snr", 28)),
                    "latency_ms": float(round(latency_ms, 3)),
                    "motion_score": float(round(motion_score, 3)),
                    "dominant_freq_hz": float(round(dominant_freq_hz, 3)),
                    "port": port,
                    "model_path": str(MODEL_PATH),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True)):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))
    except Exception as exc:
        print(f"[ERROR] inference_loop_dl crashed: {exc}", flush=True)
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()


def inference_loop_rf() -> None:
    rf_model_dir = Path(str(runtime_cfg.get("rf_model_dir", "artifacts_ml")))
    rf_model_path = rf_model_dir / "rf_har_model.joblib"
    rf_scaler_path = rf_model_dir / "rf_feature_scaler.joblib"
    rf_label_encoder_path = rf_model_dir / "rf_label_encoder.joblib"
    rf_meta_path = rf_model_dir / "rf_meta.json"

    rf_pca_path = rf_model_dir / "rf_pca_transformer.joblib"

    if not (
        rf_model_path.exists()
        and rf_scaler_path.exists()
        and rf_pca_path.exists()
        and rf_label_encoder_path.exists()
        and rf_meta_path.exists()
    ):
        print(f"[ERROR] RF artifacts missing in {rf_model_dir}", flush=True)
        return

    model = joblib.load(rf_model_path)
    scaler = joblib.load(rf_scaler_path)
    pca = joblib.load(rf_pca_path)
    label_encoder = joblib.load(rf_label_encoder_path)
    meta = json.loads(rf_meta_path.read_text(encoding="utf-8"))

    labels = [str(x) for x in list(getattr(label_encoder, "classes_", meta.get("classes", [])))]
    window_size = int(meta.get("window_size", 450))
    step_size = int(meta.get("step_size", 15))
    sampling_rate_hz = float(meta.get("sampling_rate_hz", 102.0))
    median_window_size = int(meta.get("median_window_size", 5))
    butter_cutoff_hz = float(meta.get("butter_cutoff_hz", 10.0))
    drop_start = int(meta.get("drop_subcarrier_start", 26))
    drop_end = int(meta.get("drop_subcarrier_end", 38))
    expected_raw_features = 128

    port = choose_port(str(runtime_cfg["port"]))
    if port is None:
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    print(
        f"[INFO] Live RF inference started on {port} | baud={int(runtime_cfg['baud'])} | "
        f"window={window_size} step={step_size} expected_raw_features={expected_raw_features}",
        flush=True,
    )

    buffer = deque(maxlen=window_size)
    sample_count = 0
    parsed_count = 0
    dropped_parse = 0
    dropped_len = 0
    dropped_shape = 0
    last_status_ts = time.time()

    vote_window = max(1, int(runtime_cfg.get("vote_window", 7)))
    switch_confidence = float(runtime_cfg.get("switch_confidence", 0.60))
    switch_persistence = max(1, int(runtime_cfg.get("switch_persistence", 2)))

    pred_history: deque[str] = deque(maxlen=vote_window)
    stable_activity = "Empty"
    pending_activity: Optional[str] = None
    pending_count = 0

    try:
        with serial.Serial(port, int(runtime_cfg["baud"]), timeout=float(runtime_cfg["timeout"])) as ser:
            while True:
                raw = ser.readline()
                if not raw:
                    continue

                packet = parse_serial_packet(raw.decode(errors="ignore"))
                if packet is None:
                    dropped_parse += 1
                    continue

                csi = packet["csi"]
                if csi.shape[0] != expected_raw_features:
                    dropped_len += 1
                    continue

                buffer.append(csi)
                sample_count += 1
                parsed_count += 1

                now = time.time()
                if (
                    now - last_status_ts >= 2.0
                    and bool(runtime_cfg.get("print_live", True))
                    and bool(runtime_cfg.get("verbose_live", False))
                ):
                    print(
                        f"[WAIT] parsed={parsed_count} buffer={len(buffer)}/{window_size} "
                        f"drop_parse={dropped_parse} drop_len={dropped_len} drop_shape={dropped_shape}",
                        flush=True,
                    )
                    last_status_ts = now

                if len(buffer) < window_size or sample_count % step_size != 0:
                    continue

                raw_window = np.asarray(buffer, dtype=np.float64)
                start = time.perf_counter()

                processed = preprocess_rf_window(
                    raw_window,
                    drop_start=drop_start,
                    drop_end=drop_end,
                    median_window_size=median_window_size,
                    butter_cutoff_hz=butter_cutoff_hz,
                    sampling_rate_hz=sampling_rate_hz,
                )
                if processed.ndim != 2 or processed.shape[0] != window_size:
                    dropped_shape += 1
                    continue

                processed_pca = pca.transform(processed)

                feature_vector = extract_rf_window_features(processed_pca, fs_hz=sampling_rate_hz)
                if feature_vector.ndim != 1:
                    dropped_shape += 1
                    continue

                feature_scaled = scaler.transform(feature_vector[np.newaxis, :])
                probs = model.predict_proba(feature_scaled)[0]
                latency_ms = (time.perf_counter() - start) * 1000.0

                prob_map = build_probabilities(probs=np.asarray(probs, dtype=np.float32), labels=labels)

                raw_activity = max(prob_map, key=prob_map.get)
                raw_confidence = float(prob_map[raw_activity])

                pred_history.append(raw_activity)
                voted_activity = majority_label(pred_history, fallback=raw_activity)

                if raw_confidence < switch_confidence:
                    candidate_activity = stable_activity
                else:
                    candidate_activity = voted_activity

                if candidate_activity != stable_activity:
                    if pending_activity == candidate_activity:
                        pending_count += 1
                    else:
                        pending_activity = candidate_activity
                        pending_count = 1

                    if pending_count >= switch_persistence:
                        stable_activity = candidate_activity
                        pending_activity = None
                        pending_count = 0
                else:
                    pending_activity = None
                    pending_count = 0

                motion_score = compute_motion_score(processed)
                dominant_freq_hz = compute_dominant_freq_hz(processed_pca, fs_hz=sampling_rate_hz)

                activity = stable_activity
                if bool(runtime_cfg.get("rule_assist", True)):
                    activity = apply_rule_assist(activity, prob_map, motion_score, dominant_freq_hz)
                confidence = float(prob_map.get(activity, raw_confidence))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": prob_map,
                    "rssi": int(packet.get("rssi", -55)),
                    "snr": int(packet.get("snr", 28)),
                    "latency_ms": float(round(latency_ms, 3)),
                    "motion_score": float(round(motion_score, 3)),
                    "dominant_freq_hz": float(round(dominant_freq_hz, 3)),
                    "port": port,
                    "model_path": str(rf_model_path),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True)):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))
    except Exception as exc:
        print(f"[ERROR] inference_loop_rf crashed: {exc}", flush=True)
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()


app = FastAPI(title="HAR Real-time SSE")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    t = threading.Thread(target=inference_loop, daemon=True)
    t.start()


@app.get("/stream")
def stream():
    def event_generator():
        while True:
            payload = state.get()
            if time.time() - payload.get("ts", 0) > 2.0:
                payload["connected"] = False
            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(STREAM_INTERVAL_SEC)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/")
def root():
    return {
        "service": "HAR Real-time SSE backend",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "stream": "/stream",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    args = parse_args()
    runtime_cfg.update(
        {
            "port": args.port,
            "baud": args.baud,
            "timeout": args.timeout,
            "skip_emd": args.skip_emd,
            "mock": args.mock,
            "vote_window": args.vote_window,
            "switch_confidence": args.switch_confidence,
            "switch_persistence": args.switch_persistence,
            "rule_assist": not args.no_rule_assist,
            "print_live": not args.no_print_live,
            "verbose_live": args.verbose_live,
            "squat_min_conf": args.squat_min_conf,
            "squat_margin": args.squat_margin,
            "dynamic_motion_threshold": args.dynamic_motion_threshold,
            "static_motion_threshold": args.static_motion_threshold,
            "inference_mode": args.inference_mode,
            "rf_model_dir": args.rf_model_dir,
        }
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.api_port)
"""
Real-time HAR backend with FastAPI + SSE.
- Reads ESP32 CSI packets from serial.
- Runs model inference in a background thread.
- Streams latest predictions at /stream every 500ms.
"""

import argparse
import ast
import csv
import json
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import serial
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from serial.tools import list_ports

try:
    import tensorflow as tf
except Exception:
    tf = None

from preprocess_star_pipeline import (
    csi_to_amplitude,
    apply_median_filter,
    apply_butterworth_lowpass,
    apply_emd_remove_high_freq,
    minmax_normalize,
    select_first_subcarriers,
)

MODEL_PATH = Path("artifacts/har_cnn_gru.h5")
LABELS_PATH = Path("artifacts/labels.json")
RF_MODEL_PATH = Path("artifacts_ml/rf_har_model.joblib")
RF_SCALER_PATH = Path("artifacts_ml/rf_feature_scaler.joblib")
RF_LABEL_ENCODER_PATH = Path("artifacts_ml/rf_label_encoder.joblib")
RF_META_PATH = Path("artifacts_ml/rf_meta.json")
DEFAULT_SERIAL_PORT = "COM16"
DEFAULT_BAUD = 921600
DEFAULT_TIMEOUT = 0.2
STREAM_INTERVAL_SEC = 0.5

DISPLAY_KEYS = ["Empty", "Walking", "Standing", "Jumping", "squat"]
NUMBER_REGEX = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class SharedState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload = {
            "activity": "Empty",
            "confidence": 1.0,
            "probabilities": {k: 0.0 for k in DISPLAY_KEYS},
            "rssi": -55,
            "snr": 28,
            "latency_ms": 0.0,
            "connected": False,
            "port": DEFAULT_SERIAL_PORT,
            "model_path": str(RF_MODEL_PATH if RF_MODEL_PATH.exists() else MODEL_PATH),
            "ts": time.time(),
        }
        self._payload["probabilities"]["Empty"] = 1.0

    def set(self, payload: Dict) -> None:
        with self._lock:
            self._payload = payload

    def get(self) -> Dict:
        with self._lock:
            return dict(self._payload)


state = SharedState()
runtime_cfg: Dict = {
    "port": DEFAULT_SERIAL_PORT,
    "baud": DEFAULT_BAUD,
    "timeout": DEFAULT_TIMEOUT,
    "skip_emd": False,
    "mock": False,
    "vote_window": 4,
    "switch_confidence": 0.60,
    "switch_persistence": 2,
    "rule_assist": True,
    "print_live": True,
    "verbose_live": False,
    "squat_min_conf": 0.55,
    "squat_margin": 0.15,
    "inference_mode": "auto",
    "rf_model_dir": "artifacts_ml",
}


def parse_args():
    parser = argparse.ArgumentParser(description="HAR FastAPI SSE backend")
    parser.add_argument("--port", type=str, default=DEFAULT_SERIAL_PORT, help="Serial port (e.g., COM16)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Serial read timeout")
    parser.add_argument("--skip-emd", action="store_true", help="Skip EMD in live inference")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="FastAPI host")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port")
    parser.add_argument("--mock", action="store_true", help="Run mock activity stream without serial device")
    parser.add_argument("--vote-window", type=int, default=7, help="Majority vote window size for stable class output")
    parser.add_argument("--switch-confidence", type=float, default=0.60, help="Minimum confidence to allow class switch")
    parser.add_argument("--switch-persistence", type=int, default=2, help="Consecutive accepted windows required before switching class")
    parser.add_argument("--no-rule-assist", action="store_true", help="Disable lightweight motion/cadence rule correction")
    parser.add_argument("--no-print-live", action="store_true", help="Disable live prediction logs in terminal")
    parser.add_argument("--verbose-live", action="store_true", help="Print detailed live logs (top2, motion, wait stats)")
    parser.add_argument("--squat-min-conf", type=float, default=0.55, help="Minimum squat probability to accept squat as final activity")
    parser.add_argument("--squat-margin", type=float, default=0.15, help="Required squat-vs-next probability margin to keep squat")
    parser.add_argument("--inference-mode", type=str, default="auto", choices=["auto", "rf", "dl"], help="Inference backend mode")
    parser.add_argument("--rf-model-dir", type=str, default="artifacts_ml", help="Directory containing RF model artifacts")
    return parser.parse_args()


def choose_port(preferred: str) -> Optional[str]:
    ports = [p.device for p in list_ports.comports()]
    if preferred in ports:
        return preferred
    return ports[0] if ports else None


def _parse_data_array(data_field):
    if isinstance(data_field, list):
        return np.asarray(data_field, dtype=np.float32)

    if isinstance(data_field, str):
        text = data_field.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None

        if isinstance(parsed, list):
            try:
                return np.asarray(parsed, dtype=np.float32)
            except Exception:
                return None

        matches = NUMBER_REGEX.findall(text)
        if matches:
            return np.asarray([float(x) for x in matches], dtype=np.float32)

    return None


def parse_serial_packet(line: str) -> Optional[Dict]:
    text = line.strip()
    if not text:
        return None

    # dict/json packet
    packet = None
    try:
        packet = json.loads(text)
    except Exception:
        try:
            packet = ast.literal_eval(text)
        except Exception:
            packet = None

    if isinstance(packet, dict):
        packet_type = str(packet.get("type", "")).upper()
        if packet_type and packet_type != "CSI_DATA":
            return None

        csi = _parse_data_array(packet.get("data"))
        if csi is None:
            return None

        rssi = int(packet.get("rssi", -55))
        noise_floor = int(packet.get("noise_floor", -95))
        return {"csi": csi, "rssi": rssi, "snr": int(rssi - noise_floor)}

    # CSV row packet from ESP32 log
    try:
        row = next(csv.reader([text]))
    except Exception:
        row = None

    if row and len(row) >= 25 and row[0] == "CSI_DATA":
        csi = _parse_data_array(row[-1])
        if csi is None:
            return None
        try:
            rssi = int(row[3])
        except Exception:
            rssi = -55
        try:
            noise_floor = int(row[15])
        except Exception:
            noise_floor = -95
        return {"csi": csi, "rssi": rssi, "snr": int(rssi - noise_floor)}

    # fallback: extract bracket list
    left = text.find("[")
    right = text.rfind("]")
    if left != -1 and right != -1 and right > left:
        csi = _parse_data_array(text[left:right + 1])
        if csi is not None:
            return {"csi": csi, "rssi": -55, "snr": 28}

    return None


def preprocess_live_window(
    raw_window: np.ndarray,
    *,
    median_window_size: int,
    butter_cutoff_hz: float,
    sampling_rate_hz: float,
    emd_remove_first_imfs: int,
    keep_subcarriers: int,
    skip_emd: bool,
) -> np.ndarray:
    amp = csi_to_amplitude(raw_window, assume_real_imag_pairs=True)
    med = apply_median_filter(amp, window_size=median_window_size)
    low = apply_butterworth_lowpass(med, cutoff_hz=butter_cutoff_hz, fs_hz=sampling_rate_hz, order=8)
    if skip_emd or emd_remove_first_imfs <= 0:
        signal = low
    else:
        signal = apply_emd_remove_high_freq(low, remove_first_imfs=emd_remove_first_imfs)
    norm = minmax_normalize(signal)
    return select_first_subcarriers(norm, n_subcarriers=keep_subcarriers)


def standardize_live_window(window_t_f: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Per-window z-score across time for each feature/subcarrier.
    Input/output shape: (time_steps, features)
    """
    mean = window_t_f.mean(axis=0, keepdims=True)
    std = window_t_f.std(axis=0, keepdims=True)
    std = np.maximum(std, eps)
    return (window_t_f - mean) / std


def build_subcarrier_mask(n_subcarriers: int, drop_start: int, drop_end: int) -> np.ndarray:
    mask = np.ones(n_subcarriers, dtype=bool)
    s = max(0, int(drop_start))
    e = min(n_subcarriers - 1, int(drop_end))
    if s <= e:
        mask[s : e + 1] = False
    return mask


def safe_skew(x: np.ndarray, axis: int) -> np.ndarray:
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = (x - mean) / std
    return np.mean(z**3, axis=axis)


def safe_kurtosis(x: np.ndarray, axis: int) -> np.ndarray:
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = (x - mean) / std
    return np.mean(z**4, axis=axis) - 3.0


def spectral_features(signal_1d: np.ndarray, fs_hz: float) -> tuple[float, float, float]:
    if signal_1d.size < 4:
        return 0.0, 0.0, 0.0

    x = signal_1d - float(np.mean(signal_1d))
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)

    band = (freqs >= 0.2) & (freqs <= 10.0)
    if not np.any(band):
        return 0.0, 0.0, 0.0

    band_spec = spectrum[band]
    band_freqs = freqs[band]
    if np.all(band_spec <= 0):
        return 0.0, 0.0, 0.0

    dom_idx = int(np.argmax(band_spec))
    dom_freq = float(band_freqs[dom_idx])
    energy = float(np.sum(band_spec**2) / max(1, band_spec.size))
    p = band_spec / (np.sum(band_spec) + 1e-12)
    entropy = float(-np.sum(p * np.log2(p + 1e-12)))
    return dom_freq, energy, entropy


def band_energy_ratios(signal_1d: np.ndarray, fs_hz: float) -> tuple[float, float, float]:
    if signal_1d.size < 4:
        return 0.0, 0.0, 0.0

    x = signal_1d - float(np.mean(signal_1d))
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
    total = float(np.sum(spectrum))
    if total <= 1e-12:
        return 0.0, 0.0, 0.0

    low = float(np.sum(spectrum[(freqs >= 0.2) & (freqs < 1.2)])) / total
    mid = float(np.sum(spectrum[(freqs >= 1.2) & (freqs < 3.0)])) / total
    high = float(np.sum(spectrum[(freqs >= 3.0) & (freqs <= 8.0)])) / total
    return low, mid, high


def extract_rf_window_features(window_t_f: np.ndarray, fs_hz: float) -> np.ndarray:
    mean_f = np.mean(window_t_f, axis=0)
    std_f = np.std(window_t_f, axis=0)
    var_f = np.var(window_t_f, axis=0)
    min_f = np.min(window_t_f, axis=0)
    max_f = np.max(window_t_f, axis=0)
    ptp_f = max_f - min_f
    skew_f = safe_skew(window_t_f, axis=0)
    kurt_f = safe_kurtosis(window_t_f, axis=0)

    dt = np.diff(window_t_f, axis=0)
    motion_f = np.mean(np.abs(dt), axis=0) if dt.size else np.zeros(window_t_f.shape[1], dtype=np.float32)

    avg_signal = np.mean(window_t_f, axis=1)
    dom_freq, spec_energy, spec_entropy = spectral_features(avg_signal, fs_hz=fs_hz)
    band_low, band_mid, band_high = band_energy_ratios(avg_signal, fs_hz=fs_hz)

    avg_dt = np.diff(avg_signal)
    avg_dt_abs = np.abs(avg_dt) if avg_dt.size else np.array([0.0], dtype=np.float32)
    p95_abs_dt = float(np.percentile(avg_dt_abs, 95))
    p99_abs_dt = float(np.percentile(avg_dt_abs, 99))
    max_abs_dt = float(np.max(avg_dt_abs))
    mean_abs_dt = float(np.mean(avg_dt_abs))
    burst_ratio = p95_abs_dt / (mean_abs_dt + 1e-6)

    rms = float(np.sqrt(np.mean(avg_signal**2)))
    crest_factor = float(np.max(np.abs(avg_signal)) / (rms + 1e-6))
    amp_p10 = float(np.percentile(avg_signal, 10))
    amp_p90 = float(np.percentile(avg_signal, 90))
    amp_iqr = float(np.percentile(avg_signal, 75) - np.percentile(avg_signal, 25))
    amp_range_ratio = (amp_p90 - amp_p10) / (abs(float(np.median(avg_signal))) + 1e-6)

    global_stats = np.array(
        [
            float(np.mean(avg_signal)),
            float(np.std(avg_signal)),
            float(np.var(avg_signal)),
            float(np.max(avg_signal) - np.min(avg_signal)),
            float(np.mean(np.abs(np.diff(avg_signal)))) if avg_signal.size > 1 else 0.0,
            dom_freq,
            spec_energy,
            spec_entropy,
            band_low,
            band_mid,
            band_high,
            p95_abs_dt,
            p99_abs_dt,
            max_abs_dt,
            mean_abs_dt,
            burst_ratio,
            crest_factor,
            amp_iqr,
            amp_range_ratio,
        ],
        dtype=np.float32,
    )

    return np.concatenate([mean_f, std_f, var_f, ptp_f, skew_f, kurt_f, motion_f, global_stats], axis=0).astype(np.float32)


def preprocess_rf_window(
    raw_window: np.ndarray,
    drop_start: int,
    drop_end: int,
    median_window_size: int,
    butter_cutoff_hz: float,
    sampling_rate_hz: float,
) -> np.ndarray:
    amp = csi_to_amplitude(raw_window, assume_real_imag_pairs=True)
    amp = apply_median_filter(amp, window_size=median_window_size)
    amp = apply_butterworth_lowpass(amp, cutoff_hz=butter_cutoff_hz, fs_hz=sampling_rate_hz, order=8)
    mask = build_subcarrier_mask(amp.shape[1], drop_start=drop_start, drop_end=drop_end)
    return amp[:, mask]


def to_display_label(raw_label: str) -> str:
    name = raw_label.strip().lower()
    mapping = {
        "empty": "Empty",
        "walking": "Walking",
        "standing": "Standing",
        "jumping": "Jumping",
        "falling": "Jumping",
        "squat": "squat",
        "squats": "squat",
    }
    return mapping.get(name, raw_label.title())


def build_probabilities(probs: np.ndarray, labels: list[str]) -> Dict[str, float]:
    out = {k: 0.0 for k in DISPLAY_KEYS}
    for idx, label in enumerate(labels):
        key = to_display_label(label)
        if key in out:
            out[key] = float(probs[idx])
    total = sum(out.values())
    if total > 0:
        out = {k: float(v / total) for k, v in out.items()}
    return out


def majority_label(history: deque[str], fallback: str) -> str:
    if not history:
        return fallback

    counts: Dict[str, int] = {}
    for item in history:
        counts[item] = counts.get(item, 0) + 1

    max_count = max(counts.values())
    candidates = [k for k, v in counts.items() if v == max_count]
    if len(candidates) == 1:
        return candidates[0]

    # Tie-breaker: most recent among tied labels.
    for item in reversed(history):
        if item in candidates:
            return item

    return fallback


def compute_motion_score(raw_window: np.ndarray) -> float:
    if raw_window.shape[0] < 2:
        return 0.0
    dt = np.diff(raw_window, axis=0)
    return float(np.mean(np.abs(dt)))


def compute_dominant_freq_hz(processed_window: np.ndarray, fs_hz: float) -> float:
    """
    Estimate dominant cadence frequency from averaged processed subcarrier signal.
    processed_window shape: (time_steps, features)
    """
    if processed_window.shape[0] < 4:
        return 0.0

    x = np.mean(processed_window, axis=1)
    x = x - np.mean(x)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / fs_hz)

    band_mask = (freqs >= 0.5) & (freqs <= 5.0)
    if not np.any(band_mask):
        return 0.0

    band_spec = spectrum[band_mask]
    band_freqs = freqs[band_mask]
    idx = int(np.argmax(band_spec))
    return float(band_freqs[idx])


def apply_rule_assist(activity: str, prob_map: Dict[str, float], motion_score: float, dom_freq_hz: float) -> str:
    static_labels = ["Empty", "Standing"]
    dynamic_labels = ["Walking", "Jumping", "squat"]

    dynamic_score = max(prob_map.get(k, 0.0) for k in dynamic_labels)
    static_score = max(prob_map.get(k, 0.0) for k in static_labels)

    # Static-vs-dynamic correction using temporal motion intensity.
    if activity in static_labels and motion_score >= 12.0 and dynamic_score >= 0.35:
        return max(dynamic_labels, key=lambda k: prob_map.get(k, 0.0))

    if activity in dynamic_labels and motion_score <= 7.5 and static_score >= 0.35:
        return max(static_labels, key=lambda k: prob_map.get(k, 0.0))

    # Walking-vs-jumping correction using cadence.
    if activity == "Walking" and dom_freq_hz >= 2.6 and prob_map.get("Jumping", 0.0) >= 0.25:
        return "Jumping"

    if activity == "Jumping" and dom_freq_hz <= 2.1 and prob_map.get("Walking", 0.0) >= 0.25:
        return "Walking"

    # Squat overprediction guard: accept squat only if confidence + margin are strong.
    if activity == "squat":
        squat_prob = float(prob_map.get("squat", 0.0))
        others = [(k, float(v)) for k, v in prob_map.items() if k != "squat"]
        next_label, next_prob = max(others, key=lambda x: x[1]) if others else ("squat", 0.0)

        min_conf = float(runtime_cfg.get("squat_min_conf", 0.55))
        min_margin = float(runtime_cfg.get("squat_margin", 0.15))

        if squat_prob < min_conf or (squat_prob - next_prob) < min_margin:
            return next_label

    return activity


def print_live_result(payload: Dict, *, detailed: bool = False) -> None:
    ts = time.strftime("%H:%M:%S")
    conf = float(payload.get("confidence", 0.0))

    if conf < 0.75:
        return

    if not detailed:
        print(
            f"[{ts}] final_activity={payload.get('activity')} confidence={conf:.2f} ({conf * 100.0:.1f}%)",
            flush=True,
        )
        return

    probs = payload.get("probabilities", {})
    top2 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
    top2_text = " | ".join([f"{name}:{score:.2f}" for name, score in top2])
    print(
        (
            f"[{ts}] act={payload.get('activity')} conf={conf:.2f} "
            f"rssi={payload.get('rssi')} snr={payload.get('snr')} "
            f"motion={float(payload.get('motion_score', 0.0)):.2f} "
            f"freq={float(payload.get('dominant_freq_hz', 0.0)):.2f}Hz "
            f"lat={float(payload.get('latency_ms', 0.0)):.1f}ms top2=[{top2_text}]"
        ),
        flush=True,
    )


def mock_loop() -> None:
    ordered_sequence = [
        "Empty", "Standing", "Walking", "Jumping", "squat",
        "Standing", "Jumping", "Walking", "squat", "Empty",
    ]

    steps_per_activity = max(1, int(round(12.0 / STREAM_INTERVAL_SEC)))
    global_step = 0

    telemetry_targets = {
        "Empty": (-61.0, 29.0, 2.8),
        "Standing": (-59.0, 27.0, 3.0),
        "Walking": (-56.0, 24.0, 3.8),
        "Jumping": (-54.0, 22.0, 4.4),
        "squat": (-55.0, 23.0, 4.0),
    }

    while True:
        for activity in ordered_sequence:
            rssi_target, snr_target, lat_target = telemetry_targets[activity]

            for local_step in range(steps_per_activity):
                base = {k: 0.025 for k in DISPLAY_KEYS}
                base[activity] = 0.9
                confidence = base[activity]

                phase = (global_step + local_step) * 0.25
                rssi = int(round(rssi_target + 1.5 * np.sin(phase)))
                snr = int(round(snr_target + 1.2 * np.cos(phase * 0.9)))
                latency_ms = float(round(lat_target + 0.35 * (1 + np.sin(phase * 1.2)), 3))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": base,
                    "rssi": rssi,
                    "snr": snr,
                    "latency_ms": latency_ms,
                    "port": str(runtime_cfg.get("port", "COM16")),
                    "model_path": str(MODEL_PATH),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True)):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))

                time.sleep(STREAM_INTERVAL_SEC)
            global_step += steps_per_activity


def _resolve_inference_mode() -> str:
    mode = str(runtime_cfg.get("inference_mode", "auto")).lower()
    if mode in {"rf", "dl"}:
        return mode

    rf_model_dir = Path(str(runtime_cfg.get("rf_model_dir", "artifacts_ml")))
    rf_ready = all(
        (rf_model_dir / name).exists()
        for name in ["rf_har_model.joblib", "rf_feature_scaler.joblib", "rf_label_encoder.joblib", "rf_meta.json"]
    )
    return "rf" if rf_ready else "dl"


def inference_loop() -> None:
    if bool(runtime_cfg.get("mock", False)):
        mock_loop()
        return

    mode = _resolve_inference_mode()
    if mode == "rf":
        inference_loop_rf()
        return
    inference_loop_dl()


def inference_loop_dl() -> None:
    if tf is None:
        print("[ERROR] TensorFlow is not available for DL mode.", flush=True)
        return

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    labels = meta.get("labels", ["empty", "walking", "standing", "falling", "squat"])
    window_size = int(meta.get("window_size", 450))
    step_size = int(meta.get("step_size", 15))
    expected_raw_features = int(meta.get("expected_raw_features", 128))
    expected_features = int(meta.get("num_features", 49))

    median_window_size = int(meta.get("median_window_size", 5))
    butter_cutoff_hz = float(meta.get("butter_cutoff_hz", 10.0))
    sampling_rate_hz = float(meta.get("sampling_rate_hz", 100.0))
    emd_remove_first_imfs = int(meta.get("emd_remove_first_imfs", 2))
    keep_subcarriers = int(meta.get("keep_subcarriers", expected_features))

    port = choose_port(runtime_cfg["port"])
    if port is None:
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    print(
        f"[INFO] Live inference started on {port} | baud={int(runtime_cfg['baud'])} | "
        f"window={window_size} step={step_size} expected_raw_features={expected_raw_features}",
        flush=True,
    )

    buffer = deque(maxlen=window_size)
    sample_count = 0
    parsed_count = 0
    dropped_parse = 0
    dropped_len = 0
    last_status_ts = time.time()

    vote_window = max(1, int(runtime_cfg.get("vote_window", 7)))
    switch_confidence = float(runtime_cfg.get("switch_confidence", 0.60))
    switch_persistence = max(1, int(runtime_cfg.get("switch_persistence", 2)))

    pred_history: deque[str] = deque(maxlen=vote_window)
    stable_activity = "Empty"
    pending_activity: Optional[str] = None
    pending_count = 0

    try:
        with serial.Serial(port, int(runtime_cfg["baud"]), timeout=float(runtime_cfg["timeout"])) as ser:
            while True:
                raw = ser.readline()
                if not raw:
                    continue

                packet = parse_serial_packet(raw.decode(errors="ignore"))
                if packet is None:
                    dropped_parse += 1
                    continue

                csi = packet["csi"]
                if csi.shape[0] != expected_raw_features:
                    dropped_len += 1
                    continue

                buffer.append(csi)
                sample_count += 1
                parsed_count += 1

                now = time.time()
                if (
                    now - last_status_ts >= 2.0
                    and bool(runtime_cfg.get("print_live", True))
                    and bool(runtime_cfg.get("verbose_live", False))
                ):
                    print(
                        f"[WAIT] parsed={parsed_count} buffer={len(buffer)}/{window_size} "
                        f"drop_parse={dropped_parse} drop_len={dropped_len}",
                        flush=True,
                    )
                    last_status_ts = now

                if len(buffer) < window_size or sample_count % step_size != 0:
                    continue

                raw_window = np.asarray(buffer, dtype=np.float64)
                motion_score = compute_motion_score(raw_window)

                start = time.perf_counter()
                processed = preprocess_live_window(
                    raw_window,
                    median_window_size=median_window_size,
                    butter_cutoff_hz=butter_cutoff_hz,
                    sampling_rate_hz=sampling_rate_hz,
                    emd_remove_first_imfs=emd_remove_first_imfs,
                    keep_subcarriers=keep_subcarriers,
                    skip_emd=bool(runtime_cfg["skip_emd"]),
                )
                if processed.shape[1] != expected_features:
                    continue

                processed = standardize_live_window(processed)
                dominant_freq_hz = compute_dominant_freq_hz(processed, fs_hz=sampling_rate_hz)

                probs = model.predict(processed[np.newaxis, ...], verbose=0)[0]
                latency_ms = (time.perf_counter() - start) * 1000.0
                prob_map = build_probabilities(probs, labels)

                raw_activity = max(prob_map, key=prob_map.get)
                raw_confidence = float(prob_map[raw_activity])

                pred_history.append(raw_activity)
                voted_activity = majority_label(pred_history, fallback=raw_activity)

                if raw_confidence < switch_confidence:
                    candidate_activity = stable_activity
                else:
                    candidate_activity = voted_activity

                if candidate_activity != stable_activity:
                    if pending_activity == candidate_activity:
                        pending_count += 1
                    else:
                        pending_activity = candidate_activity
                        pending_count = 1

                    if pending_count >= switch_persistence:
                        stable_activity = candidate_activity
                        pending_activity = None
                        pending_count = 0
                else:
                    pending_activity = None
                    pending_count = 0

                activity = stable_activity
                if bool(runtime_cfg.get("rule_assist", True)):
                    activity = apply_rule_assist(activity, prob_map, motion_score, dominant_freq_hz)
                confidence = float(prob_map.get(activity, raw_confidence))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": prob_map,
                    "rssi": int(packet.get("rssi", -55)),
                    "snr": int(packet.get("snr", 28)),
                    "latency_ms": float(round(latency_ms, 3)),
                    "motion_score": float(round(motion_score, 3)),
                    "dominant_freq_hz": float(round(dominant_freq_hz, 3)),
                    "port": port,
                    "model_path": str(MODEL_PATH),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True)):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))
    except Exception as exc:
        print(f"[ERROR] inference_loop_dl crashed: {exc}", flush=True)
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()


def inference_loop_rf() -> None:
    rf_model_dir = Path(str(runtime_cfg.get("rf_model_dir", "artifacts_ml")))
    rf_model_path = rf_model_dir / "rf_har_model.joblib"
    rf_scaler_path = rf_model_dir / "rf_feature_scaler.joblib"
    rf_label_encoder_path = rf_model_dir / "rf_label_encoder.joblib"
    rf_meta_path = rf_model_dir / "rf_meta.json"

    if not (rf_model_path.exists() and rf_scaler_path.exists() and rf_label_encoder_path.exists() and rf_meta_path.exists()):
        print(f"[ERROR] RF artifacts missing in {rf_model_dir}", flush=True)
        return

    model = joblib.load(rf_model_path)
    scaler = joblib.load(rf_scaler_path)
    label_encoder = joblib.load(rf_label_encoder_path)
    meta = json.loads(rf_meta_path.read_text(encoding="utf-8"))

    labels = [str(x) for x in list(getattr(label_encoder, "classes_", meta.get("classes", [])))]
    window_size = int(meta.get("window_size", 450))
    step_size = int(meta.get("step_size", 15))
    sampling_rate_hz = float(meta.get("sampling_rate_hz", 102.0))
    drop_start = int(meta.get("drop_subcarrier_start", 26))
    drop_end = int(meta.get("drop_subcarrier_end", 38))
    expected_raw_features = 128

    port = choose_port(str(runtime_cfg["port"]))
    if port is None:
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()
        return

    print(
        f"[INFO] Live RF inference started on {port} | baud={int(runtime_cfg['baud'])} | "
        f"window={window_size} step={step_size} expected_raw_features={expected_raw_features}",
        flush=True,
    )

    buffer = deque(maxlen=window_size)
    sample_count = 0
    parsed_count = 0
    dropped_parse = 0
    dropped_len = 0
    dropped_shape = 0
    last_status_ts = time.time()

    vote_window = max(1, int(runtime_cfg.get("vote_window", 7)))
    switch_confidence = float(runtime_cfg.get("switch_confidence", 0.60))
    switch_persistence = max(1, int(runtime_cfg.get("switch_persistence", 2)))

    pred_history: deque[str] = deque(maxlen=vote_window)
    stable_activity = "Empty"
    pending_activity: Optional[str] = None
    pending_count = 0

    try:
        with serial.Serial(port, int(runtime_cfg["baud"]), timeout=float(runtime_cfg["timeout"])) as ser:
            while True:
                raw = ser.readline()
                if not raw:
                    continue

                packet = parse_serial_packet(raw.decode(errors="ignore"))
                if packet is None:
                    dropped_parse += 1
                    continue

                csi = packet["csi"]
                if csi.shape[0] != expected_raw_features:
                    dropped_len += 1
                    continue

                buffer.append(csi)
                sample_count += 1
                parsed_count += 1

                now = time.time()
                if (
                    now - last_status_ts >= 2.0
                    and bool(runtime_cfg.get("print_live", True))
                    and bool(runtime_cfg.get("verbose_live", False))
                ):
                    print(
                        f"[WAIT] parsed={parsed_count} buffer={len(buffer)}/{window_size} "
                        f"drop_parse={dropped_parse} drop_len={dropped_len} drop_shape={dropped_shape}",
                        flush=True,
                    )
                    last_status_ts = now

                if len(buffer) < window_size or sample_count % step_size != 0:
                    continue

                raw_window = np.asarray(buffer, dtype=np.float64)
                start = time.perf_counter()

                processed = preprocess_rf_window(raw_window, drop_start=drop_start, drop_end=drop_end)
                if processed.ndim != 2 or processed.shape[0] != window_size:
                    dropped_shape += 1
                    continue

                feature_vector = extract_rf_window_features(processed, fs_hz=sampling_rate_hz)
                if feature_vector.ndim != 1:
                    dropped_shape += 1
                    continue

                feature_scaled = scaler.transform(feature_vector[np.newaxis, :])
                probs = model.predict_proba(feature_scaled)[0]
                latency_ms = (time.perf_counter() - start) * 1000.0

                prob_map = build_probabilities(probs=np.asarray(probs, dtype=np.float32), labels=labels)

                raw_activity = max(prob_map, key=prob_map.get)
                raw_confidence = float(prob_map[raw_activity])

                pred_history.append(raw_activity)
                voted_activity = majority_label(pred_history, fallback=raw_activity)

                if raw_confidence < switch_confidence:
                    candidate_activity = stable_activity
                else:
                    candidate_activity = voted_activity

                if candidate_activity != stable_activity:
                    if pending_activity == candidate_activity:
                        pending_count += 1
                    else:
                        pending_activity = candidate_activity
                        pending_count = 1

                    if pending_count >= switch_persistence:
                        stable_activity = candidate_activity
                        pending_activity = None
                        pending_count = 0
                else:
                    pending_activity = None
                    pending_count = 0

                motion_score = compute_motion_score(processed)
                dominant_freq_hz = compute_dominant_freq_hz(processed, fs_hz=sampling_rate_hz)

                activity = stable_activity
                if bool(runtime_cfg.get("rule_assist", True)):
                    activity = apply_rule_assist(activity, prob_map, motion_score, dominant_freq_hz)
                confidence = float(prob_map.get(activity, raw_confidence))

                payload = {
                    "activity": activity,
                    "confidence": float(confidence),
                    "probabilities": prob_map,
                    "rssi": int(packet.get("rssi", -55)),
                    "snr": int(packet.get("snr", 28)),
                    "latency_ms": float(round(latency_ms, 3)),
                    "motion_score": float(round(motion_score, 3)),
                    "dominant_freq_hz": float(round(dominant_freq_hz, 3)),
                    "port": port,
                    "model_path": str(rf_model_path),
                    "connected": True,
                    "ts": time.time(),
                }
                state.set(payload)
                if bool(runtime_cfg.get("print_live", True) and confidence>=0.75):
                    print_live_result(payload, detailed=bool(runtime_cfg.get("verbose_live", False)))
    except Exception as exc:
        print(f"[ERROR] inference_loop_rf crashed: {exc}", flush=True)
        if bool(runtime_cfg.get("mock", False)):
            mock_loop()


app = FastAPI(title="HAR Real-time SSE")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    t = threading.Thread(target=inference_loop, daemon=True)
    t.start()


@app.get("/stream")
def stream():
    def event_generator():
        while True:
            payload = state.get()
            if time.time() - payload.get("ts", 0) > 2.0:
                payload["connected"] = False
            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(STREAM_INTERVAL_SEC)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/")
def root():
    return {
        "service": "HAR Real-time SSE backend",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "stream": "/stream",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    args = parse_args()
    runtime_cfg.update(
        {
            "port": args.port,
            "baud": args.baud,
            "timeout": args.timeout,
            "skip_emd": args.skip_emd,
            "mock": args.mock,
            "vote_window": args.vote_window,
            "switch_confidence": args.switch_confidence,
            "switch_persistence": args.switch_persistence,
            "rule_assist": not args.no_rule_assist,
            "print_live": not args.no_print_live,
            "verbose_live": args.verbose_live,
            "squat_min_conf": args.squat_min_conf,
            "squat_margin": args.squat_margin,
            "inference_mode": args.inference_mode,
            "rf_model_dir": args.rf_model_dir,
        }
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.api_port)
