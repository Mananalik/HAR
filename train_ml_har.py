"""
Train a traditional ML HAR model from ESP32 CSI CSV files.

This script is designed for the dataset layout:
    data/
      empty/*.csv
      walking/*.csv
      standing/*.csv
      jumping/*.csv
      squats/*.csv

Pipeline summary:
1) Load CSV rows and parse CSI vectors from the "data" column.
2) Convert interleaved real/imag CSI values to amplitude.
3) Remove null/noisy subcarriers and apply sliding windows.
4) Extract explicit time/frequency features per window.
5) Train RandomForest with strict file-grouped train/validation split (80/20).
6) Plot train/validation accuracy and loss-style curve (log-loss proxy).
7) Plot confusion matrix and print classification report.
8) Measure average inference latency per window.
9) Save model and metadata under artifacts_ml/.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import time
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

from preprocess_star_pipeline import apply_butterworth_lowpass, apply_median_filter

NUMBER_REGEX = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ML HAR model from CSI CSV dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts_ml"), help="Output directory")
    parser.add_argument("--window-size", type=int, default=250, help="Sliding window size in packets")
    parser.add_argument("--step-size", type=int, default=25, help="Sliding step size in packets")
    parser.add_argument("--sampling-rate", type=float, default=102.0, help="Sampling rate in Hz")
    parser.add_argument("--median-window-size", type=int, default=5, help="Median filter window size (odd)")
    parser.add_argument("--butter-cutoff-hz", type=float, default=10.0, help="Butterworth low-pass cutoff frequency")
    parser.add_argument("--pca-components", type=int, default=6, help="Number of PCA components after filtering")
    parser.add_argument("--drop-subcarrier-start", type=int, default=-1, help="Optional start index (inclusive) to drop")
    parser.add_argument("--drop-subcarrier-end", type=int, default=-1, help="Optional end index (inclusive) to drop")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--split-mode",
        type=str,
        default="group",
        choices=["group", "random"],
        help="Validation split strategy: group=file-level split (recommended) or random window split",
    )
    parser.add_argument("--max-trees", type=int, default=300, help="RandomForest max estimators")
    parser.add_argument("--tree-step", type=int, default=10, help="Estimator increment for curve plotting")
    parser.add_argument(
        "--disable-motion-filter",
        action="store_true",
        help="Disable class-aware motion filtering for standing/squats windows",
    )
    parser.add_argument(
        "--squats-motion-quantile",
        type=float,
        default=0.55,
        help="Keep squats windows with motion score >= this class quantile",
    )
    parser.add_argument(
        "--standing-motion-quantile",
        type=float,
        default=0.75,
        help="Keep standing windows with motion score <= this class quantile",
    )
    return parser.parse_args()


def parse_csi_array(text: str) -> np.ndarray | None:
    text = str(text).strip()
    if not text:
        return None

    parsed = None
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

    matches = pd.Series([text]).str.findall(NUMBER_REGEX).iloc[0]
    if matches:
        try:
            return np.asarray([float(v) for v in matches], dtype=np.float32)
        except Exception:
            return None

    return None


def to_amplitude(csi: np.ndarray) -> np.ndarray | None:
    if csi.ndim != 1 or csi.size < 4 or csi.size % 2 != 0:
        return None

    pairs = csi.reshape(-1, 2)
    real = pairs[:, 0]
    imag = pairs[:, 1]
    amp = np.sqrt(real * real + imag * imag)
    return amp.astype(np.float32)


def build_subcarrier_mask(n_subcarriers: int, drop_start: int, drop_end: int) -> np.ndarray:
    mask = np.ones(n_subcarriers, dtype=bool)
    s = max(0, drop_start)
    e = min(n_subcarriers - 1, drop_end)
    if s <= e:
        mask[s : e + 1] = False
    return mask


def preprocess_file_frames(
    frames: np.ndarray,
    median_window_size: int,
    butter_cutoff_hz: float,
    fs_hz: float,
) -> np.ndarray:
    med = apply_median_filter(frames, window_size=median_window_size)
    return apply_butterworth_lowpass(med, cutoff_hz=butter_cutoff_hz, fs_hz=fs_hz, order=8)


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


def extract_window_features(window_t_f: np.ndarray, fs_hz: float) -> np.ndarray:
    # window_t_f shape: (time_steps, features)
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

    return np.concatenate(
        [mean_f, std_f, var_f, ptp_f, skew_f, kurt_f, motion_f, global_stats],
        axis=0,
    ).astype(np.float32)


def iter_csv_files(data_dir: Path) -> Iterable[tuple[str, Path]]:
    for class_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        label = class_dir.name.lower().strip()
        for csv_file in sorted(class_dir.glob("*.csv")):
            yield label, csv_file


def load_file_amplitude_frames(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path)
    if "data" not in df.columns:
        return np.empty((0, 0), dtype=np.float32)

    rows = []
    for payload in df["data"].astype(str):
        csi = parse_csi_array(payload)
        if csi is None:
            continue
        amp = to_amplitude(csi)
        if amp is None:
            continue
        rows.append(amp)

    if not rows:
        return np.empty((0, 0), dtype=np.float32)

    n_features = rows[0].shape[0]
    cleaned = [r for r in rows if r.shape[0] == n_features]
    if not cleaned:
        return np.empty((0, 0), dtype=np.float32)

    return np.asarray(cleaned, dtype=np.float32)


def build_feature_dataset(
    data_dir: Path,
    window_size: int,
    step_size: int,
    fs_hz: float,
    median_window_size: int,
    butter_cutoff_hz: float,
    drop_start: int,
    drop_end: int,
    use_motion_filter: bool,
    squats_motion_quantile: float,
    standing_motion_quantile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int], dict[str, int], dict[str, float]]:
    records: list[tuple[np.ndarray, str, str, float]] = []

    mask = None

    for label, csv_path in iter_csv_files(data_dir):
        frames = load_file_amplitude_frames(csv_path)
        if frames.size == 0:
            continue

        frames = preprocess_file_frames(
            frames,
            median_window_size=median_window_size,
            butter_cutoff_hz=butter_cutoff_hz,
            fs_hz=fs_hz,
        )

        if mask is None:
            mask = build_subcarrier_mask(frames.shape[1], drop_start=drop_start, drop_end=drop_end)

        if frames.shape[1] != mask.shape[0]:
            continue

        frames = frames[:, mask]
        if frames.shape[0] < window_size:
            continue

        group_id = f"{label}/{csv_path.name}"
        for start in range(0, frames.shape[0] - window_size + 1, step_size):
            window = frames[start : start + window_size]
            motion_score = float(np.mean(np.abs(np.diff(window, axis=0)))) if window.shape[0] > 1 else 0.0
            records.append((window, label, group_id, motion_score))

    if not records:
        raise RuntimeError("No training windows were created. Check data format and window settings.")

    motion_thresholds: dict[str, float] = {}
    if use_motion_filter:
        squats_scores = [m for _, lbl, _, m in records if lbl == "squats"]
        standing_scores = [m for _, lbl, _, m in records if lbl == "standing"]

        squats_thr = float(np.quantile(squats_scores, squats_motion_quantile)) if squats_scores else 0.0
        standing_thr = float(np.quantile(standing_scores, standing_motion_quantile)) if standing_scores else 0.0
        motion_thresholds["squats_min_motion"] = squats_thr
        motion_thresholds["standing_max_motion"] = standing_thr

        filtered: list[tuple[np.ndarray, str, str, float]] = []
        for feat, lbl, grp, motion in records:
            if lbl == "squats" and motion < squats_thr:
                continue
            if lbl == "standing" and motion > standing_thr:
                continue
            filtered.append((feat, lbl, grp, motion))
        records = filtered

    if not records:
        raise RuntimeError("All windows were filtered out. Relax motion-filter quantiles.")

    features = [r[0] for r in records]
    labels = [r[1] for r in records]
    groups = [r[2] for r in records]

    per_class_windows: dict[str, int] = {}
    per_file_windows: dict[str, int] = {}
    for _, lbl, grp, _ in records:
        per_class_windows[lbl] = per_class_windows.get(lbl, 0) + 1
        per_file_windows[grp] = per_file_windows.get(grp, 0) + 1

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    g = np.asarray(groups)
    return x, y, g, per_class_windows, per_file_windows, motion_thresholds


def grouped_train_val_split(
    y_labels: np.ndarray,
    groups: np.ndarray,
    val_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_idx_parts = []
    val_idx_parts = []

    # Split file groups within each class so every class is represented in validation.
    for label in sorted(np.unique(y_labels)):
        class_idx = np.where(y_labels == label)[0]
        class_groups = np.unique(groups[class_idx])

        if class_groups.size < 2:
            raise RuntimeError(
                f"Class '{label}' has fewer than 2 files; grouped split requires at least 2 files per class."
            )

        shuffled = class_groups.copy()
        rng.shuffle(shuffled)

        n_val_groups = max(1, int(round(class_groups.size * val_size)))
        n_val_groups = min(n_val_groups, class_groups.size - 1)

        val_groups = set(shuffled[:n_val_groups].tolist())
        class_val_mask = np.isin(groups[class_idx], list(val_groups))

        val_idx_parts.append(class_idx[class_val_mask])
        train_idx_parts.append(class_idx[~class_val_mask])

    train_idx = np.concatenate(train_idx_parts)
    val_idx = np.concatenate(val_idx_parts)
    return train_idx, val_idx


def train_rf_with_curves(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    max_trees: int,
    tree_step: int,
    random_state: int,
) -> tuple[RandomForestClassifier, dict[str, list[float]]]:
    clf: RandomForestClassifier | None = None

    history = {
        "n_estimators": [],
        "train_acc": [],
        "val_acc": [],
        "train_loss": [],
        "val_loss": [],
    }

    for n_trees in range(tree_step, max_trees + 1, tree_step):
        clf = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=random_state,
            class_weight=None,
        )
        clf.fit(x_train, y_train)

        train_pred = clf.predict(x_train)
        val_pred = clf.predict(x_val)
        train_proba = clf.predict_proba(x_train)
        val_proba = clf.predict_proba(x_val)

        history["n_estimators"].append(float(n_trees))
        history["train_acc"].append(float(accuracy_score(y_train, train_pred)))
        history["val_acc"].append(float(accuracy_score(y_val, val_pred)))
        history["train_loss"].append(float(log_loss(y_train, train_proba, labels=clf.classes_)))
        history["val_loss"].append(float(log_loss(y_val, val_proba, labels=clf.classes_)))

    if clf is None:
        raise RuntimeError("RandomForest training did not run; check max_trees and tree_step values.")
    return clf, history


def plot_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    x = history["n_estimators"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(x, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[0].plot(x, history["val_acc"], label="Validation Accuracy", linewidth=2)
    axes[0].set_title("Training vs Validation Accuracy")
    axes[0].set_xlabel("Number of Trees")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(x, history["train_loss"], label="Train Loss", linewidth=2)
    axes[1].plot(x, history["val_loss"], label="Validation Loss", linewidth=2)
    axes[1].set_title("Training vs Validation Loss (Log Loss)")
    axes[1].set_xlabel("Number of Trees")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_conf_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], out_path: Path) -> None:
    label_ids = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(model: RandomForestClassifier, out_path: Path, top_k: int = 25) -> None:
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_k]
    vals = importances[idx]
    names = [f"f_{i}" for i in idx]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=vals, y=names, orient="h", color="#4C78A8")
    plt.title(f"Top {top_k} Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def average_latency_ms(model: RandomForestClassifier, x_val: np.ndarray) -> float:
    timings_ms = []
    for i in range(x_val.shape[0]):
        one = x_val[i : i + 1]
        t0 = time.perf_counter()
        _ = model.predict_proba(one)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
    return float(np.mean(timings_ms)) if timings_ms else math.nan


def main() -> None:
    args = parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Building feature dataset...")
    x, y_labels, groups, class_window_counts, file_window_counts, motion_thresholds = build_feature_dataset(
        data_dir=args.data_dir,
        window_size=args.window_size,
        step_size=args.step_size,
        fs_hz=args.sampling_rate,
        median_window_size=args.median_window_size,
        butter_cutoff_hz=args.butter_cutoff_hz,
        drop_start=args.drop_subcarrier_start,
        drop_end=args.drop_subcarrier_end,
        use_motion_filter=not args.disable_motion_filter,
        squats_motion_quantile=args.squats_motion_quantile,
        standing_motion_quantile=args.standing_motion_quantile,
    )

    print(f"[INFO] Samples (windows): {x.shape[0]}")
    print(f"[INFO] Window tensor shape: {x.shape}")
    print(f"[INFO] Per-class windows: {class_window_counts}")
    print(f"[INFO] Distinct files used: {len(file_window_counts)}")
    if motion_thresholds:
        print(f"[INFO] Motion filter thresholds: {motion_thresholds}")

    le = LabelEncoder()
    y = le.fit_transform(y_labels)

    if args.split_mode == "group":
        train_idx, val_idx = grouped_train_val_split(
            y_labels=y_labels,
            groups=groups,
            val_size=args.val_size,
            random_state=args.random_state,
        )
        x_train, x_val = x[train_idx], x[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        print("[INFO] Split mode: group (file-level, leakage-safe)")
    else:
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=args.val_size,
            random_state=args.random_state,
            stratify=y,
        )
        print("[INFO] Split mode: random (window-level)")

    print(f"[INFO] Train windows: {x_train.shape[0]} | Val windows: {x_val.shape[0]}")

    n_subcarriers = int(x_train.shape[2])
    n_components = max(2, min(int(args.pca_components), n_subcarriers))
    pca = PCA(n_components=n_components)
    pca.fit(x_train.reshape(-1, n_subcarriers))

    x_train_pca = np.asarray([pca.transform(w) for w in x_train], dtype=np.float32)
    x_val_pca = np.asarray([pca.transform(w) for w in x_val], dtype=np.float32)

    x_train_feat = np.asarray([extract_window_features(w, fs_hz=args.sampling_rate) for w in x_train_pca], dtype=np.float32)
    x_val_feat = np.asarray([extract_window_features(w, fs_hz=args.sampling_rate) for w in x_val_pca], dtype=np.float32)

    print(f"[INFO] PCA components used: {n_components}")
    print(f"[INFO] Features per window (post-PCA): {x_train_feat.shape[1]}")

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_feat)
    x_val_scaled = scaler.transform(x_val_feat)

    print("[INFO] Training RandomForest with staged curves...")
    model, history = train_rf_with_curves(
        x_train=x_train_scaled,
        y_train=y_train,
        x_val=x_val_scaled,
        y_val=y_val,
        max_trees=args.max_trees,
        tree_step=args.tree_step,
        random_state=args.random_state,
    )

    val_pred = model.predict(x_val_scaled)
    val_acc = accuracy_score(y_val, val_pred)
    class_names = list(le.classes_)

    print(f"[RESULT] Validation Accuracy: {val_acc:.4f}")
    print("\n[RESULT] Classification Report")
    print(classification_report(y_val, val_pred, target_names=class_names, digits=4))

    latency = average_latency_ms(model, x_val_scaled)
    print(f"[RESULT] Average inference latency per window: {latency:.4f} ms")

    curve_plot_path = args.artifacts_dir / "training_curves_rf.png"
    conf_plot_path = args.artifacts_dir / "confusion_matrix_rf.png"
    fi_plot_path = args.artifacts_dir / "feature_importance_rf.png"

    plot_training_curves(history, curve_plot_path)
    plot_conf_matrix(y_val, val_pred, class_names=class_names, out_path=conf_plot_path)
    plot_feature_importance(model, fi_plot_path, top_k=25)

    report_text = classification_report(y_val, val_pred, target_names=class_names, digits=4)
    (args.artifacts_dir / "classification_report_rf.txt").write_text(report_text, encoding="utf-8")

    joblib.dump(model, args.artifacts_dir / "rf_har_model.joblib")
    joblib.dump(scaler, args.artifacts_dir / "rf_feature_scaler.joblib")
    joblib.dump(pca, args.artifacts_dir / "rf_pca_transformer.joblib")
    joblib.dump(le, args.artifacts_dir / "rf_label_encoder.joblib")

    metadata = {
        "model_type": "RandomForestClassifier",
        "split_mode": args.split_mode,
        "window_size": args.window_size,
        "step_size": args.step_size,
        "sampling_rate_hz": args.sampling_rate,
        "median_window_size": args.median_window_size,
        "butter_cutoff_hz": args.butter_cutoff_hz,
        "pca_components": int(n_components),
        "drop_subcarrier_start": args.drop_subcarrier_start,
        "drop_subcarrier_end": args.drop_subcarrier_end,
        "motion_filter": {
            "enabled": not args.disable_motion_filter,
            "squats_motion_quantile": args.squats_motion_quantile,
            "standing_motion_quantile": args.standing_motion_quantile,
            "thresholds": motion_thresholds,
        },
        "num_windows": int(x.shape[0]),
        "num_files": int(len(file_window_counts)),
        "num_features": int(x_train_feat.shape[1]),
        "classes": class_names,
        "validation_accuracy": float(val_acc),
        "avg_latency_ms": float(latency),
        "per_class_windows": class_window_counts,
        "per_file_windows": file_window_counts,
        "plots": {
            "training_curves": str(curve_plot_path),
            "confusion_matrix": str(conf_plot_path),
            "feature_importance": str(fi_plot_path),
        },
    }
    (args.artifacts_dir / "rf_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[INFO] Saved artifacts:")
    print(f"  - {args.artifacts_dir / 'rf_har_model.joblib'}")
    print(f"  - {args.artifacts_dir / 'rf_feature_scaler.joblib'}")
    print(f"  - {args.artifacts_dir / 'rf_pca_transformer.joblib'}")
    print(f"  - {args.artifacts_dir / 'rf_label_encoder.joblib'}")
    print(f"  - {curve_plot_path}")
    print(f"  - {conf_plot_path}")
    print(f"  - {fi_plot_path}")
    print(f"  - {args.artifacts_dir / 'classification_report_rf.txt'}")
    print(f"  - {args.artifacts_dir / 'rf_meta.json'}")


if __name__ == "__main__":
    main()
