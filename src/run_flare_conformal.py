import json
import os
import numpy as np
import pandas as pd
import torch

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from baseline.model import BaselineCNN

from conformal.prediction import calibrate, prediction_sets, evaluate


DATA_DIR = "data/processed"
MODEL_PATH = "results/baseline/baseline_cnn.pt"
FLARE_DIR = "results/flare"
OUTPUT_DIR = "results/flare/conformal"

ALPHAS = [0.05, 0.1, 0.2]


def load_data(split, sequence_length):
    X = np.load(f"{DATA_DIR}/X_{split}.npy", allow_pickle=False)
    y = np.load(f"{DATA_DIR}/y_{split}.npy", allow_pickle=False)

    if X.ndim != 2 or X.shape[1] != sequence_length:
        raise ValueError(f"Invalid X_{split} shape.")

    if not np.isfinite(X).all():
        raise ValueError(f"X_{split} contains invalid values.")

    if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid y_{split}.")

    return X, y.astype(int)


def predict(model, X):
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(X), 256):
            batch = torch.tensor(
                X[start:start + 256],
                dtype=torch.float32
            ).unsqueeze(1)

            logits = model(batch)
            probabilities.extend(
                torch.sigmoid(logits).numpy().reshape(-1)
            )

    return np.asarray(probabilities)


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = BaselineCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    sequence_length = checkpoint["sequence_length"]
    baseline_threshold = checkpoint.get("threshold", 0.5)

    # Original clean calibration data.
    X_cal, y_cal = load_data("cal", sequence_length)

    # Original test labels.
    y_test = np.load(
        f"{DATA_DIR}/y_test.npy",
        allow_pickle=False
    ).astype(int)

    # Flare-contaminated test data.
    X_flare = np.load(
        f"{FLARE_DIR}/X_test_flare.npy",
        allow_pickle=False
    )

    if X_flare.ndim != 2 or X_flare.shape[1] != sequence_length:
        raise ValueError("Invalid flare test data shape.")

    if len(X_flare) != len(y_test):
        raise ValueError("Flare test data and labels do not align.")

    if not np.isfinite(X_flare).all():
        raise ValueError("Flare test data contains invalid values.")

    # Obtain probabilities.
    cal_probabilities = predict(model, X_cal)
    flare_probabilities = predict(model, X_flare)

    all_metrics = []

    for alpha in ALPHAS:

        threshold, scores, rank = calibrate(
            cal_probabilities,
            y_cal,
            alpha
        )

        sets = prediction_sets(
            flare_probabilities,
            threshold
        )

        metrics, decisions, covered = evaluate(
            flare_probabilities,
            y_test,
            sets,
            baseline_threshold
        )

        metrics["alpha"] = alpha
        metrics["target_coverage"] = 1 - alpha
        metrics["threshold"] = (
            None if np.isinf(threshold) else float(threshold)
        )
        metrics["threshold_is_infinite"] = bool(np.isinf(threshold))
        metrics["quantile_rank"] = int(rank)
        metrics["n_calibration"] = len(y_cal)
        metrics["n_test"] = len(y_test)
        metrics["baseline_threshold"] = baseline_threshold

        all_metrics.append(metrics)

        predictions = pd.DataFrame({
            "sample_index": np.arange(len(y_test)),
            "y_true": y_test,
            "p_positive": flare_probabilities,
            "baseline_prediction": (
                flare_probabilities >= baseline_threshold
            ).astype(int),
            "include_0": sets[:, 0],
            "include_1": sets[:, 1],
            "set_size": sets.sum(axis=1),
            "decision": decisions,
            "abstain": decisions == -1,
            "covered": covered,
        })

        predictions.to_csv(
            f"{OUTPUT_DIR}/predictions_alpha_{alpha}.csv",
            index=False
        )

    with open(f"{OUTPUT_DIR}/metrics.json", "w") as file:
        json.dump(all_metrics, file, indent=2, allow_nan=False)

    print("\nFLARE CONFORMAL RESULTS")
    print(json.dumps(all_metrics, indent=2, allow_nan=False))
    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
