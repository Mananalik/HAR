from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

from train_ml_har import build_feature_dataset, grouped_train_val_split, extract_window_features
from serial_test import (
    compute_motion_score,
    compute_dominant_freq_hz,
    build_probabilities,
    to_display_label,
)

DISPLAY_KEYS = ["Empty", "Walking", "Standing", "Jumping", "squat"]


def apply_rule_assist_params(
    activity: str,
    prob_map: Dict[str, float],
    motion_score: float,
    dom_freq_hz: float,
    dynamic_motion_threshold: float,
    static_motion_threshold: float,
    squat_min_conf: float,
    squat_margin: float,
) -> str:
    static_labels = ["Empty", "Standing"]
    dynamic_labels = ["Walking", "Jumping", "squat"]

    dynamic_score = max(prob_map.get(k, 0.0) for k in dynamic_labels)
    static_score = max(prob_map.get(k, 0.0) for k in static_labels)

    if activity in static_labels and motion_score >= dynamic_motion_threshold and dynamic_score >= 0.35:
        activity = max(dynamic_labels, key=lambda k: prob_map.get(k, 0.0))

    if activity in dynamic_labels and motion_score <= static_motion_threshold and static_score >= 0.35:
        activity = max(static_labels, key=lambda k: prob_map.get(k, 0.0))

    if activity == "Walking" and dom_freq_hz >= 2.6 and prob_map.get("Jumping", 0.0) >= 0.25:
        activity = "Jumping"

    if activity == "Jumping" and dom_freq_hz <= 2.1 and prob_map.get("Walking", 0.0) >= 0.25:
        activity = "Walking"

    if activity == "squat":
        squat_prob = float(prob_map.get("squat", 0.0))
        others = [(k, float(v)) for k, v in prob_map.items() if k != "squat"]
        next_label, next_prob = max(others, key=lambda x: x[1]) if others else ("squat", 0.0)
        if squat_prob < squat_min_conf or (squat_prob - next_prob) < squat_margin:
            activity = next_label

    return activity


def main() -> None:
    artifacts_dir = Path("artifacts_ml")
    data_dir = Path("data")

    meta = json.loads((artifacts_dir / "rf_meta.json").read_text(encoding="utf-8"))
    model = joblib.load(artifacts_dir / "rf_har_model.joblib")
    scaler = joblib.load(artifacts_dir / "rf_feature_scaler.joblib")
    pca = joblib.load(artifacts_dir / "rf_pca_transformer.joblib")
    label_encoder = joblib.load(artifacts_dir / "rf_label_encoder.joblib")

    x, y_labels, groups, _, _, _ = build_feature_dataset(
        data_dir=data_dir,
        window_size=int(meta["window_size"]),
        step_size=int(meta["step_size"]),
        fs_hz=float(meta["sampling_rate_hz"]),
        median_window_size=int(meta.get("median_window_size", 5)),
        butter_cutoff_hz=float(meta.get("butter_cutoff_hz", 8.0)),
        drop_start=int(meta.get("drop_subcarrier_start", -1)),
        drop_end=int(meta.get("drop_subcarrier_end", -1)),
        use_motion_filter=False,
        squats_motion_quantile=0.55,
        standing_motion_quantile=0.75,
    )

    train_idx, val_idx = grouped_train_val_split(
        y_labels=y_labels,
        groups=groups,
        val_size=0.2,
        random_state=42,
    )
    _ = train_idx
    x_val = x[val_idx]
    y_val = y_labels[val_idx]

    labels = [str(x) for x in list(getattr(label_encoder, "classes_", []))]
    fs_hz = float(meta.get("sampling_rate_hz", 102.0))

    raw_prob_maps: List[Dict[str, float]] = []
    motion_scores: List[float] = []
    dom_freqs: List[float] = []

    for raw_window in x_val:
        # x_val windows are already filtered/masked by build_feature_dataset.
        processed = raw_window
        processed_pca = pca.transform(processed)
        feature_vector = extract_window_features(processed_pca, fs_hz=fs_hz)
        feature_scaled = scaler.transform(feature_vector[np.newaxis, :])
        probs = model.predict_proba(feature_scaled)[0]
        prob_map = build_probabilities(np.asarray(probs, dtype=np.float32), labels)

        raw_prob_maps.append(prob_map)
        motion_scores.append(compute_motion_score(processed))
        dom_freqs.append(compute_dominant_freq_hz(processed_pca, fs_hz=fs_hz))

    y_true = np.asarray([to_display_label(lbl) for lbl in y_val])

    dyn_grid = [0.14, 0.16, 0.18, 0.20]
    sta_grid = [0.07, 0.09, 0.11]
    squat_conf_grid = [0.50, 0.55, 0.60]
    squat_margin_grid = [0.10, 0.15, 0.20]

    best = None

    for dyn_th in dyn_grid:
        for sta_th in sta_grid:
            for squat_min_conf in squat_conf_grid:
                for squat_margin in squat_margin_grid:
                    y_pred = []
                    for i in range(len(raw_prob_maps)):
                        prob_map = raw_prob_maps[i]
                        base = max(prob_map, key=prob_map.get)
                        final = apply_rule_assist_params(
                            activity=base,
                            prob_map=prob_map,
                            motion_score=float(motion_scores[i]),
                            dom_freq_hz=float(dom_freqs[i]),
                            dynamic_motion_threshold=float(dyn_th),
                            static_motion_threshold=float(sta_th),
                            squat_min_conf=float(squat_min_conf),
                            squat_margin=float(squat_margin),
                        )
                        y_pred.append(final)

                    y_pred_arr = np.asarray(y_pred)
                    acc = float(accuracy_score(y_true, y_pred_arr))
                    macro_f1 = float(f1_score(y_true, y_pred_arr, labels=DISPLAY_KEYS, average="macro", zero_division=0))
                    empty_recall = float(
                        recall_score(y_true == "Empty", y_pred_arr == "Empty", average="binary", zero_division=0)
                    )
                    walk_recall = float(
                        recall_score(y_true == "Walking", y_pred_arr == "Walking", average="binary", zero_division=0)
                    )

                    score = macro_f1 + 0.35 * empty_recall + 0.20 * walk_recall
                    row = {
                        "dynamic_motion_threshold": dyn_th,
                        "static_motion_threshold": sta_th,
                        "squat_min_conf": squat_min_conf,
                        "squat_margin": squat_margin,
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "empty_recall": empty_recall,
                        "walking_recall": walk_recall,
                        "score": score,
                    }
                    if best is None or row["score"] > best["score"]:
                        best = row

    assert best is not None

    print("[CALIBRATION] Best threshold set:")
    print(json.dumps(best, indent=2))

    print("\n[RECOMMENDED] serial_test.py flags:")
    print(
        "--dynamic-motion-threshold {0:.2f} --static-motion-threshold {1:.2f} --squat-min-conf {2:.2f} --squat-margin {3:.2f}".format(
            best["dynamic_motion_threshold"],
            best["static_motion_threshold"],
            best["squat_min_conf"],
            best["squat_margin"],
        )
    )


if __name__ == "__main__":
    main()
