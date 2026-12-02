import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "data/processed"
SEED = 42

X = np.load(f"{DATA_DIR}/X.npy")
y = np.load(f"{DATA_DIR}/y.npy")
metadata = pd.read_csv(f"{DATA_DIR}/processed_metadata.csv")

if not (len(X) == len(y) == len(metadata)):
    raise ValueError("X, y, and metadata have different lengths.")

if not np.array_equal(y, metadata["label"].to_numpy()):
    raise ValueError("Metadata labels do not match y.npy row order.")

indices = np.arange(len(X))

# Reproduce the original standard split.
train_idx, temp_idx = train_test_split(
    indices, test_size=0.40, random_state=SEED, stratify=y
)

val_idx, remaining_idx = train_test_split(
    temp_idx, test_size=0.625, random_state=SEED,
    stratify=y[temp_idx]
)

cal_idx, test_idx = train_test_split(
    remaining_idx, test_size=0.60, random_state=SEED,
    stratify=y[remaining_idx]
)

# Verify the recreated test labels match the saved test labels.
y_test = np.load(f"{DATA_DIR}/y_test.npy")

if not np.array_equal(y[test_idx], y_test):
    raise ValueError(
        "Recreated test split does not match existing y_test.npy. "
        "Do not proceed until the split discrepancy is resolved."
    )

test_metadata = metadata.iloc[test_idx].copy()
test_metadata.insert(0, "sample_index", np.arange(len(test_idx)))

test_metadata.to_csv(
    f"{DATA_DIR}/test_metadata.csv",
    index=False
)

print(f"Saved test metadata for {len(test_metadata)} targets.")