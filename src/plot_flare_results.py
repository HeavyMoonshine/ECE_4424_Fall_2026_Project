import numpy as np
import matplotlib.pyplot as plt
import json
import os

# Project root (one directory above src)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEAN_DATA = os.path.join(ROOT_DIR, "data", "processed", "X_test.npy")
FLARE_DATA = os.path.join(ROOT_DIR, "results", "flare", "X_test_flare.npy")

CLEAN_METRICS = os.path.join(ROOT_DIR, "results", "flare", "clean_metrics.json")
FLARE_METRICS = os.path.join(ROOT_DIR, "results", "flare", "flare_metrics.json")

OUTPUT_DIR = os.path.join(ROOT_DIR, "results", "flare", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
clean = np.load(CLEAN_DATA)
flare = np.load(FLARE_DATA)

with open(CLEAN_METRICS) as f:
    clean_metrics = json.load(f)

with open(FLARE_METRICS) as f:
    flare_metrics = json.load(f)

# --------------------------------------------------
# Plot 1: Clean vs. flare light curves
# --------------------------------------------------

sample_idx = np.argmax(np.max(np.abs(flare - clean), axis=1))

plt.figure(figsize=(11, 5))
plt.plot(clean[sample_idx], label="Clean", linewidth=2)
plt.plot(flare[sample_idx], label="With Stellar Flare",
         linewidth=2, alpha=0.8)

plt.title(f"Effect of Stellar Flare Injection (Sample {sample_idx})")
plt.xlabel("Phase Bin")
plt.ylabel("Normalized Flux")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "flare_example.png"), dpi=300)
plt.show()

# --------------------------------------------------
# Plot 2: Distribution of input differences
# --------------------------------------------------

differences = np.abs(flare - clean)

plt.figure(figsize=(9, 5))
plt.hist(differences.flatten(), bins=50)
plt.axvline(
    differences.mean(),
    linestyle="--",
    label=f"Mean Difference: {differences.mean():.4f}"
)

plt.title("Distribution of Absolute Input Changes")
plt.xlabel("Absolute Flux Difference")
plt.ylabel("Number of Phase Bins")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "flare_difference_distribution.png"), dpi=300)
plt.show()

# --------------------------------------------------
# Plot 3: CNN performance comparison
# --------------------------------------------------

metrics = [
    "accuracy", "precision", "recall", "f1",
    "roc_auc", "pr_auc_average_precision"
]

labels = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"]

clean_values = [clean_metrics[m] for m in metrics]
flare_values = [flare_metrics[m] for m in metrics]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(11, 5))
plt.bar(x - width / 2, clean_values, width, label="Clean")
plt.bar(x + width / 2, flare_values, width, label="With Stellar Flare")

plt.xticks(x, labels)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("CNN Performance: Clean vs. Stellar Flare")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "flare_performance_comparison.png"), dpi=300)
plt.show()

print(f"Plots saved to: {OUTPUT_DIR}")

# --------------------------------------------------
# Plot 4: Baseline vs. conformal, clean vs. flare
# --------------------------------------------------

CLEAN_CONFORMAL_METRICS = os.path.join(
    ROOT_DIR, "results", "conformal", "metrics.json"
)

FLARE_CONFORMAL_METRICS = os.path.join(
    ROOT_DIR, "results", "flare", "conformal", "metrics.json"
)

FLARE_BASELINE_METRICS = os.path.join(
    ROOT_DIR, "results", "flare", "flare_metrics.json"
)

with open(CLEAN_CONFORMAL_METRICS) as f:
    clean_conformal = json.load(f)

with open(FLARE_CONFORMAL_METRICS) as f:
    flare_conformal = json.load(f)

with open(FLARE_BASELINE_METRICS) as f:
    flare_baseline = json.load(f)

# Index conformal results by alpha
clean_alpha = {
    round(result["alpha"], 2): result["conformal"]
    for result in clean_conformal
}

flare_alpha = {
    round(result["alpha"], 2): result["conformal"]
    for result in flare_conformal
}

alphas = [0.05, 0.10, 0.20]

# Collect metrics
baseline_clean = clean_metrics
baseline_flare = flare_baseline

plot_data = {
    "Coverage": {
        "CNN Baseline (Clean)": [1.0] * 3,
        "CNN Baseline (Flare)": [1.0] * 3,
        "Conformal (Clean)": [clean_alpha[a]["coverage"] for a in alphas],
        "Conformal (Flare)": [flare_alpha[a]["coverage"] for a in alphas],
    },
    "Abstention Rate": {
        "CNN Baseline (Clean)": [0.0] * 3,
        "CNN Baseline (Flare)": [0.0] * 3,
        "Conformal (Clean)": [clean_alpha[a]["abstention_rate"] for a in alphas],
        "Conformal (Flare)": [flare_alpha[a]["abstention_rate"] for a in alphas],
    },
    "Accuracy": {
        "CNN Baseline (Clean)": [baseline_clean["accuracy"]] * 3,
        "CNN Baseline (Flare)": [baseline_flare["accuracy"]] * 3,
        "Conformal (Clean)": [clean_alpha[a]["singleton_accuracy"] for a in alphas],
        "Conformal (Flare)": [flare_alpha[a]["singleton_accuracy"] for a in alphas],
    },
    "False Positive Rate": {
        "CNN Baseline (Clean)": [baseline_clean["false_positive_rate"]] * 3,
        "CNN Baseline (Flare)": [baseline_flare["false_positive_rate"]] * 3,
        "Conformal (Clean)": [
            clean_alpha[a]["false_positive_rate_all_negatives"] for a in alphas
        ],
        "Conformal (Flare)": [
            flare_alpha[a]["false_positive_rate_all_negatives"] for a in alphas
        ],
    },
}

# Create 2x2 comparison figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

x = np.arange(len(alphas))
width = 0.19

for ax, (title, series) in zip(axes.flat, plot_data.items()):
    for i, (label, values) in enumerate(series.items()):
        offset = (i - 1.5) * width
        ax.bar(x + offset, values, width, label=label)

    ax.set_title(title)
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(alphas)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.3)

    ax.legend(fontsize=8)

fig.suptitle(
    "CNN Baseline vs. Conformal Prediction: Clean and Flare Data",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "baseline_vs_conformal_flare.png"),
    dpi=300
)

plt.show()
