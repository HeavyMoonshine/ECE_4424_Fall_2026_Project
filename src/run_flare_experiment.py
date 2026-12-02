import os
import json
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from preprocess import process_target_with_flare

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from baseline.model import BaselineCNN


DATA_DIR = "data/processed"
BASELINE_DIR = "results/baseline"
OUTPUT_DIR = "results/flare"

SEED = 42
THRESHOLD = 0.5

AMPLITUDE = 0.005
RISE_TIME = 0.01
DECAY_TIME = 0.05

BATCH_SIZE = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# Load original test data and metadata
# --------------------------------------------------

X_clean = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy").astype(int)

metadata = pd.read_csv(
    f"{DATA_DIR}/test_metadata.csv"
)

if len(X_clean) != len(y_test) or len(y_test) != len(metadata):
    raise ValueError("Test arrays and metadata have different lengths.")

if not np.array_equal(y_test, metadata["label"].to_numpy()):
    raise ValueError("Test labels do not match test metadata.")

# --------------------------------------------------
# Generate flare-contaminated test data
# --------------------------------------------------

rng = np.random.default_rng(SEED)

X_flare = []

for _, row in metadata.iterrows():

    print(f"Injecting flare into {row['kepoi_name']}...")

    curve = process_target_with_flare(
        kepoi_name=row["kepoi_name"],
        period=row["period"],
        epoch=row["epoch"],
        rng=rng,
        amplitude=AMPLITUDE,
        rise_time=RISE_TIME,
        decay_time=DECAY_TIME,
    )

    if curve is None:
        raise RuntimeError(
            f"Could not process {row['kepoi_name']}. "
            "Stopping to preserve test-set alignment."
        )

    X_flare.append(curve)

X_flare = np.asarray(X_flare, dtype=np.float32)

if X_flare.shape != X_clean.shape:
    raise ValueError(
        f"Flare data shape {X_flare.shape} "
        f"does not match clean data shape {X_clean.shape}."
    )

np.save(f"{OUTPUT_DIR}/X_test_flare.npy", X_flare)

# --------------------------------------------------
# Load existing baseline CNN
# --------------------------------------------------

checkpoint = torch.load(
    f"{BASELINE_DIR}/baseline_cnn.pt",
    map_location=device,
    weights_only=True,
)

model = BaselineCNN().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def predict_probabilities(X):
    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).unsqueeze(1)

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(X_tensor), BATCH_SIZE):
            batch = X_tensor[start:start + BATCH_SIZE].to(device)

            logits = model(batch)
            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().reshape(-1)
            )

    return np.asarray(probabilities)


# --------------------------------------------------
# Evaluate clean and flare conditions
# --------------------------------------------------

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "n_test": int(len(y_true)),
        "threshold": THRESHOLD,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, probabilities)
        )
        metrics["pr_auc_average_precision"] = float(
            average_precision_score(y_true, probabilities)
        )

    return metrics, predictions


clean_probabilities = predict_probabilities(X_clean)
flare_probabilities = predict_probabilities(X_flare)

clean_metrics, clean_predictions = calculate_metrics(
    y_test,
    clean_probabilities
)

flare_metrics, flare_predictions = calculate_metrics(
    y_test,
    flare_probabilities
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

with open(f"{OUTPUT_DIR}/clean_metrics.json", "w") as f:
    json.dump(clean_metrics, f, indent=2)

with open(f"{OUTPUT_DIR}/flare_metrics.json", "w") as f:
    json.dump(flare_metrics, f, indent=2)

comparison = pd.DataFrame({
    "sample_index": metadata["sample_index"],
    "kepoi_name": metadata["kepoi_name"],
    "y_true": y_test,
    "clean_probability": clean_probabilities,
    "flare_probability": flare_probabilities,
    "clean_prediction": clean_predictions,
    "flare_prediction": flare_predictions,
    "clean_correct": clean_predictions == y_test,
    "flare_correct": flare_predictions == y_test,
    "prediction_changed": clean_predictions != flare_predictions,
})

comparison.to_csv(
    f"{OUTPUT_DIR}/predictions_comparison.csv",
    index=False
)

pd.DataFrame(
    confusion_matrix(y_test, flare_predictions, labels=[0, 1]),
    index=["actual_0", "actual_1"],
    columns=["predicted_0", "predicted_1"],
).to_csv(f"{OUTPUT_DIR}/flare_confusion_matrix.csv")

# Record experiment settings.
experiment = {
    "seed": SEED,
    "amplitude": AMPLITUDE,
    "rise_time_days": RISE_TIME,
    "decay_time_days": DECAY_TIME,
    "threshold": THRESHOLD,
    "n_test": len(y_test),
}

with open(f"{OUTPUT_DIR}/experiment_config.json", "w") as f:
    json.dump(experiment, f, indent=2)

print("\nCLEAN TEST METRICS")
print(json.dumps(clean_metrics, indent=2))

print("\nFLARE TEST METRICS")
print(json.dumps(flare_metrics, indent=2))

print(
    "\nPredictions changed:",
    int(comparison["prediction_changed"].sum())
)

print(f"\nResults saved to {OUTPUT_DIR}/")