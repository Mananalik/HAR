"""
STAR paper preprocessing pipeline for WiFi CSI HAR.
Paper: arXiv:2510.26148v1

Pipeline order implemented exactly as described:
1) CSI -> amplitude magnitude
2) Median filtering (nonlinear sliding window)
3) 8th-order Butterworth low-pass filtering
4) EMD decomposition and removal of high-frequency IMFs
5) Min-Max normalization
6) Retain first 49 subcarriers

Output tensor shape:
(samples, subcarriers, time_steps)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from PyEMD import EMD
import matplotlib.pyplot as plt


# =========================
# Core preprocessing blocks
# =========================

def csi_to_amplitude(csi_matrix: np.ndarray, assume_real_imag_pairs: bool | None = None) -> np.ndarray:
    """
    Convert CSI to amplitude magnitude.

    Supported input formats:
    - Complex-valued matrix: amplitude = abs(complex)
    - Real matrix where columns are [real_1, imag_1, real_2, imag_2, ...]
    - Already-amplitude matrix (left unchanged)

    Returns shape: (packets, subcarriers)
    """
    if csi_matrix.ndim != 2:
        raise ValueError("Expected 2D CSI matrix: (packets, columns)")

    if np.iscomplexobj(csi_matrix):
        return np.abs(csi_matrix)

    n_cols = csi_matrix.shape[1]

    if assume_real_imag_pairs is None:
        # ESP32 CSI often stores real/imag pairs per subcarrier (e.g., 104 cols => 52 subcarriers).
        assume_real_imag_pairs = (n_cols % 2 == 0)

    if assume_real_imag_pairs:
        real = csi_matrix[:, 0::2]
        imag = csi_matrix[:, 1::2]
        amplitude = np.sqrt(real ** 2 + imag ** 2)
        return amplitude

    # Already amplitude columns
    return csi_matrix.astype(np.float64)


def median_filter_1d(signal_1d: np.ndarray, window_size: int) -> np.ndarray:
    """
    Median filter with boundary handling described in the paper:
    y(n) = median{x(m), m in [n-k, n+k]}, with shortened window near boundaries.
    """
    if window_size % 2 == 0 or window_size < 1:
        raise ValueError("median window_size must be odd and >= 1")

    radius = window_size // 2
    n = signal_1d.shape[0]
    out = np.empty_like(signal_1d, dtype=np.float64)

    for idx in range(n):
        left = max(0, idx - radius)
        right = min(n, idx + radius + 1)
        out[idx] = np.median(signal_1d[left:right])

    return out


def apply_median_filter(amplitude: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Apply median filtering across time for each subcarrier.
    amplitude shape: (packets, subcarriers)
    """
    packets, subcarriers = amplitude.shape
    filtered = np.empty((packets, subcarriers), dtype=np.float64)
    for sc in range(subcarriers):
        filtered[:, sc] = median_filter_1d(amplitude[:, sc], window_size=window_size)
    return filtered


def apply_butterworth_lowpass(signal_2d: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 8) -> np.ndarray:
    """
    Apply low-pass filtering using an 8th-order Butterworth filter.
    signal_2d shape: (packets, subcarriers)
    """
    if order != 8:
        raise ValueError("This pipeline is defined for 8th-order Butterworth in the paper.")

    nyquist = 0.5 * fs_hz
    wn = cutoff_hz / nyquist
    if not 0 < wn < 1:
        raise ValueError("cutoff_hz must satisfy 0 < cutoff_hz < fs_hz/2")

    b, a = butter(order, wn, btype="low", analog=False)
    # Zero-phase filtering for stable denoising in offline preprocessing.
    filtered = filtfilt(b, a, signal_2d, axis=0)
    return filtered


def apply_emd_remove_high_freq(signal_2d: np.ndarray, remove_first_imfs: int = 2) -> np.ndarray:
    """
    EMD decomposition and reconstruction after removing high-frequency IMFs.

    x_filtered(t) = sum_{i=k..n} IMF_i(t) + residual(t)

    Note: the paper describes removing the first few high-frequency IMFs,
    but does not fix a single numeric k; remove_first_imfs controls that.
    """
    if remove_first_imfs < 0:
        raise ValueError("remove_first_imfs must be >= 0")

    packets, subcarriers = signal_2d.shape
    out = np.empty((packets, subcarriers), dtype=np.float64)
    emd = EMD()

    for sc in range(subcarriers):
        x = signal_2d[:, sc]
        imfs = emd.emd(x)

        if imfs.size == 0:
            out[:, sc] = x
            continue

        residue = x - np.sum(imfs, axis=0)

        if remove_first_imfs >= imfs.shape[0]:
            reconstructed = residue
        else:
            reconstructed = np.sum(imfs[remove_first_imfs:, :], axis=0) + residue

        out[:, sc] = reconstructed

    return out


def minmax_normalize(signal_2d: np.ndarray) -> np.ndarray:
    """
    Min-Max normalization per subcarrier to [0, 1].
    """
    x_min = signal_2d.min(axis=0, keepdims=True)
    x_max = signal_2d.max(axis=0, keepdims=True)
    denom = x_max - x_min
    denom[denom == 0] = 1.0
    return (signal_2d - x_min) / denom


def select_first_subcarriers(signal_2d: np.ndarray, n_subcarriers: int = 49) -> np.ndarray:
    """
    Retain first N subcarriers (paper retains first 49).
    """
    if signal_2d.shape[1] < n_subcarriers:
        raise ValueError(f"Input has {signal_2d.shape[1]} subcarriers, expected at least {n_subcarriers}")
    return signal_2d[:, :n_subcarriers]


# =========================
# Composition + dataset APIs
# =========================

def preprocess_csi_matrix(
    raw_csi: np.ndarray,
    *,
    median_window_size: int = 5,
    butter_cutoff_hz: float = 10.0,
    sampling_rate_hz: float = 100.0,
    emd_remove_first_imfs: int = 2,
    keep_subcarriers: int = 49,
    assume_real_imag_pairs: bool | None = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Run full STAR preprocessing pipeline in exact order.

    Returns:
    - processed: shape (packets, keep_subcarriers)
    - stage_outputs: dict of intermediate arrays for visualization
    """
    amp = csi_to_amplitude(raw_csi, assume_real_imag_pairs=assume_real_imag_pairs)
    med = apply_median_filter(amp, window_size=median_window_size)
    low = apply_butterworth_lowpass(med, cutoff_hz=butter_cutoff_hz, fs_hz=sampling_rate_hz, order=8)
    if emd_remove_first_imfs <= 0:
        emd = low
    else:
        emd = apply_emd_remove_high_freq(low, remove_first_imfs=emd_remove_first_imfs)
    norm = minmax_normalize(emd)
    final = select_first_subcarriers(norm, n_subcarriers=keep_subcarriers)

    return final, {
        "amplitude": amp,
        "median": med,
        "butterworth": low,
        "emd": emd,
        "normalized": norm,
        "final_49": final,
    }


def to_samples_subcarriers_time(signal_2d: np.ndarray, time_steps: int = 200, step: int | None = None) -> np.ndarray:
    """
    Segment per-file preprocessed data into 3D tensor:
    (samples, subcarriers, time_steps)
    """
    if step is None:
        step = time_steps

    packets, subcarriers = signal_2d.shape
    windows = []

    for start in range(0, packets - time_steps + 1, step):
        end = start + time_steps
        segment = signal_2d[start:end, :]          # (time_steps, subcarriers)
        windows.append(segment.T)                  # (subcarriers, time_steps)

    if not windows:
        return np.empty((0, subcarriers, time_steps), dtype=np.float64)

    return np.stack(windows, axis=0)


def load_csv_matrix(csv_path: str | Path) -> np.ndarray:
    """
    Load one CSV and return numeric matrix only.
    """
    df = pd.read_csv(csv_path)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        raise ValueError(f"No numeric columns found in {csv_path}")
    return numeric_df.to_numpy(dtype=np.float64)


def load_entire_dataset(
    data_root: str | Path,
    class_folders: List[str],
    *,
    time_steps: int = 200,
    step: int | None = None,
    median_window_size: int = 5,
    butter_cutoff_hz: float = 10.0,
    sampling_rate_hz: float = 100.0,
    emd_remove_first_imfs: int = 2,
    keep_subcarriers: int = 49,
    assume_real_imag_pairs: bool | None = None,
    plot_one_example_per_class: bool = True,
) -> Dict[str, List[np.ndarray]]:
    """
    Load and preprocess all class folders.

    Returns dict:
      class_name -> list of tensors, each with shape (samples, subcarriers, time_steps)
    """
    data_root = Path(data_root)
    dataset: Dict[str, List[np.ndarray]] = {}

    for class_name in class_folders:
        class_dir = data_root / class_name
        csv_files = sorted(class_dir.glob("*.csv"))
        if not csv_files:
            print(f"[WARN] No CSVs in {class_dir}")
            dataset[class_name] = []
            continue

        class_samples: List[np.ndarray] = []
        plotted = False

        for csv_file in csv_files:
            raw = load_csv_matrix(csv_file)
            processed, stages = preprocess_csi_matrix(
                raw,
                median_window_size=median_window_size,
                butter_cutoff_hz=butter_cutoff_hz,
                sampling_rate_hz=sampling_rate_hz,
                emd_remove_first_imfs=emd_remove_first_imfs,
                keep_subcarriers=keep_subcarriers,
                assume_real_imag_pairs=assume_real_imag_pairs,
            )

            samples_3d = to_samples_subcarriers_time(processed, time_steps=time_steps, step=step)
            if samples_3d.shape[0] > 0:
                class_samples.append(samples_3d)

            if plot_one_example_per_class and not plotted:
                plot_before_after(stages, subcarrier_idx=0, title_prefix=f"{class_name} | {csv_file.name}")
                plotted = True

        dataset[class_name] = class_samples

    return dataset


def create_labeled_dataset(preprocessed_dataset: Dict[str, List[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Convert class-wise preprocessed tensors into labeled arrays.

    Returns:
    - X: (samples, subcarriers, time_steps)
    - y: (samples,)
    - label_map: class -> integer id
    """
    label_map = {name: idx for idx, name in enumerate(sorted(preprocessed_dataset.keys()))}

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for class_name, tensor_list in preprocessed_dataset.items():
        class_id = label_map[class_name]
        for tensor in tensor_list:
            x_list.append(tensor)
            y_list.append(np.full((tensor.shape[0],), class_id, dtype=np.int64))

    if not x_list:
        return np.empty((0, 49, 0)), np.empty((0,), dtype=np.int64), label_map

    X = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y, label_map


# =========================
# Visualization
# =========================

def plot_before_after(stage_outputs: Dict[str, np.ndarray], subcarrier_idx: int = 0, title_prefix: str = "") -> None:
    """
    Plot before vs after filtering pipeline for one subcarrier.
    """
    amp = stage_outputs["amplitude"][:, subcarrier_idx]
    med = stage_outputs["median"][:, subcarrier_idx]
    low = stage_outputs["butterworth"][:, subcarrier_idx]
    emd = stage_outputs["emd"][:, subcarrier_idx]

    plt.figure(figsize=(14, 8))

    plt.subplot(2, 2, 1)
    plt.plot(amp)
    plt.title("Amplitude (before filtering)")
    plt.xlabel("Packet")
    plt.ylabel("Amplitude")

    plt.subplot(2, 2, 2)
    plt.plot(med)
    plt.title("After Median Filter")
    plt.xlabel("Packet")
    plt.ylabel("Amplitude")

    plt.subplot(2, 2, 3)
    plt.plot(low)
    plt.title("After 8th-order Butterworth LPF")
    plt.xlabel("Packet")
    plt.ylabel("Amplitude")

    plt.subplot(2, 2, 4)
    plt.plot(emd)
    plt.title("After EMD High-Frequency IMF Removal")
    plt.xlabel("Packet")
    plt.ylabel("Amplitude")

    if title_prefix:
        plt.suptitle(title_prefix)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Update to match your dataset folders.
    classes = ["standing", "walking", "jumping", "empty", "falling"]

    data = load_entire_dataset(
        data_root="data",
        class_folders=classes,
        time_steps=200,             # paper groups 200 packets as one sample
        step=200,                   # non-overlapping groups (paper style)
        median_window_size=5,       # paper gives formula; keep configurable
        butter_cutoff_hz=10.0,      # paper specifies 8th-order LPF; cutoff must be set by user/system
        sampling_rate_hz=100.0,     # paper states ~100 Hz sampling
        emd_remove_first_imfs=2,    # paper says remove first few high-frequency IMFs
        keep_subcarriers=49,
        assume_real_imag_pairs=True,
        plot_one_example_per_class=True,
    )

    X, y, label_map = create_labeled_dataset(data)

    print("X shape:", X.shape)   # (samples, subcarriers, time_steps)
    print("y shape:", y.shape)
    print("label_map:", label_map)
