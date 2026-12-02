"""Paired synthetic flare stress test for the original Kepler CNN.
Run from the repository root: python src/run_flare_robustness.py --trials 10
The original dataset, checkpoint, preprocessing and results are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261202
RATE = 0.1  # events per approximate observed day (synthetic stress, not a population estimate)
RISE = 0.01  # days, Gaussian rise timescale
DECAY = 0.05  # days, exponential decay timescale
ALPHAS = (0.05, 0.10, 0.20)
CONDITIONS = {
    "single_post": (0.005, "single", "post"),
    "frequent_mild_post": (0.005, "frequent", "post"),
    "frequent_strong_post": (0.020, "frequent", "post"),
    "frequent_strong_pre": (0.020, "frequent", "pre"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def observed_intervals(curves):
    """Union of approximate cadence-width intervals; overlapping products counted once."""
    intervals = []
    for lc in curves:
        time = np.asarray(lc.time.value, dtype=float)
        flux = np.asarray(lc.flux.value, dtype=float)
        t = np.unique(time[np.isfinite(time) & np.isfinite(flux)])
        if t.size < 2:
            continue
        cadence = np.median(np.diff(t))
        if np.isfinite(cadence) and cadence > 0:
            intervals.append(np.column_stack((t - cadence / 2, t + cadence / 2)))
    if not intervals:
        raise ValueError("No valid observation intervals")
    a = np.concatenate(intervals)
    a = a[np.argsort(a[:, 0], kind="stable")]
    running_end = np.maximum.accumulate(a[:, 1])
    starts = np.flatnonzero(np.r_[True, a[1:, 0] > running_end[:-1]])
    ends = np.r_[starts[1:] - 1, len(a) - 1]
    return np.column_stack((a[starts, 0], running_end[ends]))


def schedules(intervals, kepid, trial):
    lengths = intervals[:, 1] - intervals[:, 0]
    cumulative = np.cumsum(lengths)
    exposure = float(cumulative[-1])
    n = max(1, int(np.floor(RATE * exposure + 0.5)))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(kepid), trial]))
    u = rng.uniform(0, exposure, size=n)
    idx = np.searchsorted(cumulative, u, side="right")
    offsets = np.r_[0., cumulative[:-1]]
    peaks = intervals[idx, 0] + u - offsets[idx]
    # First event is identical for single and frequent conditions.
    return peaks, exposure


def inject(lc, peaks, amplitude):
    """Add time-domain flares relative to median flux; point-sampled, not cadence integrated.
    Evaluate only near each peak. The omitted tails are below exp(-12) of peak
    on the decay side and exp(-32) on the Gaussian rise side.
    """
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    valid = np.isfinite(t) & np.isfinite(f)
    if not valid.any():
        return lc.copy()
    scale = float(np.median(f[valid]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Nonpositive median flux in flare injection")
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort(t[indices], kind="stable")]
    sorted_t = t[indices]
    added = np.zeros(len(indices), dtype=float)
    for peak in peaks:
        l = np.searchsorted(sorted_t, peak - 8 * RISE, side="left")
        r = np.searchsorted(sorted_t, peak + 12 * DECAY, side="right")
        dt = sorted_t[l:r] - peak
        profile = np.empty_like(dt)
        rising = dt < 0
        profile[rising] = np.exp(-0.5 * (dt[rising] / RISE) ** 2)
        profile[~rising] = np.exp(-dt[~rising] / DECAY)
        added[l:r] += amplitude * scale * profile
    modified = f.copy()
    modified[indices] += added
    out = lc.copy()
    out.flux = modified * lc.flux.unit
    return out


def divide(num, denom):
    return float(num / denom) if denom else float("nan")


def metrics(y, p, decision, covered=None):
    neg, pos = y == 0, y == 1
    decided = decision != -1
    n = len(y)
    fp = int(np.sum(neg & (decision == 1)))
    fn = int(np.sum(pos & (decision == 0)))
    tp = int(np.sum(pos & (decision == 1)))
    tn = int(np.sum(neg & (decision == 0)))
    ordinary = (p >= 0.5).astype(int)
    # Exact expected random-review errors when selecting the same number of
    # decisions uniformly at random; no additional Monte Carlo necessary.
    decision_fraction = decided.mean()
    return {
        "n_test": n, "n_negative": int(neg.sum()), "n_positive": int(pos.sum()),
        "n_decided": int(decided.sum()), "n_abstained": int((~decided).sum()),
        "abstention_rate": float((~decided).mean()),
        "singleton_accuracy": divide(tp + tn, decided.sum()),
        "automatic_error_rate_all": (fp + fn) / n,
        "automatic_fp_count": fp, "automatic_fn_count": fn,
        "automatic_tp_count": tp, "automatic_tn_count": tn,
        "automatic_fpr": divide(fp, neg.sum()),
        "automatic_fnr": divide(fn, pos.sum()),
        "automatic_tpr": divide(tp, pos.sum()),
        "fpr_among_decided_negatives": divide(fp, (neg & decided).sum()),
        "fnr_among_decided_positives": divide(fn, (pos & decided).sum()),
        "negative_abstention_rate": divide((neg & ~decided).sum(), neg.sum()),
        "positive_abstention_rate": divide((pos & ~decided).sum(), pos.sum()),
        "prediction_set_coverage": float(np.mean(covered)) if covered is not None else float("nan"),
        "random_review_expected_fpr": divide(np.sum(neg & (ordinary == 1)), neg.sum()) * decision_fraction,
        "random_review_expected_fnr": divide(np.sum(pos & (ordinary == 0)), pos.sum()) * decision_fraction,
        "random_review_expected_error_rate": float(np.mean(ordinary != y) * decision_fraction),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import lightkurve
    import sklearn
    from sklearn.model_selection import train_test_split
    from baseline.model import BaselineCNN
    from conformal.prediction import calibrate, prediction_sets, evaluate
    import preprocess as pp
    from flare_noise import inject_stellar_flare

    # Repository code uses relative paths for raw light curves.
    import os
    os.chdir(ROOT)
    out = ROOT / "results" / ("flare_robustness" if args.trials == 10 else f"flare_robustness_trials_{args.trials}")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {out}")
    snapshot = ROOT / "results/original_v1/dataset_snapshot"
    original = ROOT / "results/original_v1"
    model_path = ROOT / "results/baseline/baseline_cnn.pt"
    historic = json.loads((original / "stress_noise_reproduced_v1/experiment_manifest.json").read_text())
    expected = {p.replace("\\", "/"): h for p, h in historic["file_sha256"].items()}
    files = [model_path, *(snapshot / f"{s}.npy" for s in ("X_cal", "y_cal", "X_test", "y_test"))]
    hashes = {}
    for f in files:
        key = f.relative_to(ROOT).as_posix()
        hashes[key] = sha256(f)
        if hashes[key] != expected[key]:
            raise RuntimeError(f"Original file hash mismatch: {key}")
    X = np.load(snapshot / "X.npy", allow_pickle=False)
    y = np.load(snapshot / "y.npy", allow_pickle=False)
    X_test = np.load(snapshot / "X_test.npy", allow_pickle=False)
    y_test = np.load(snapshot / "y_test.npy", allow_pickle=False).astype(int)
    X_cal = np.load(snapshot / "X_cal.npy", allow_pickle=False)
    y_cal = np.load(snapshot / "y_cal.npy", allow_pickle=False).astype(int)
    meta = pd.read_csv(snapshot / "processed_metadata.csv")
    test_meta = pd.read_csv(ROOT / "data/processed/test_metadata.csv")
    if (X.shape != (197, 500) or X_test.shape != (30, 500) or X_cal.shape != (20, 500)
        or not np.array_equal(y, meta.label.to_numpy())):
        raise RuntimeError("Unexpected original dataset")
    train, temp = train_test_split(np.arange(len(y)), test_size=.4, random_state=42, stratify=y)
    val, rem = train_test_split(temp, test_size=.625, random_state=42, stratify=y[temp])
    cal, test = train_test_split(rem, test_size=.6, random_state=42, stratify=y[rem])
    for idx, xpart, ypart in ((test, X_test, y_test), (cal, X_cal, y_cal)):
        if not (np.array_equal(X[idx], xpart) and np.array_equal(y[idx], ypart)):
            raise RuntimeError("Split alignment failure")
    cols = ["kepid", "kepoi_name", "label", "period", "epoch"]
    pd.testing.assert_frame_equal(meta.iloc[test][cols].reset_index(drop=True), test_meta[cols],
                                  check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    if not np.array_equal(test_meta.sample_index.to_numpy(), np.arange(30)):
        raise RuntimeError("Unexpected test sample order")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint["sequence_length"] != 500 or checkpoint.get("threshold", .5) != .5:
        raise RuntimeError("Unexpected checkpoint settings")
    model = BaselineCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    def predict(features):
        with torch.inference_mode():
            return torch.sigmoid(model(torch.tensor(features, dtype=torch.float32).unsqueeze(1))).numpy().reshape(-1)
    p_clean = predict(X_test)
    p_cal = predict(X_cal)
    thresholds = {a: float(calibrate(p_cal, y_cal, a)[0]) for a in ALPHAS}
    reference = pd.read_csv(original / "baseline/test_predictions.csv")
    reference_cal = pd.read_csv(original / "conformal/calibration_scores.csv")
    if not (np.array_equal(reference.y_true.to_numpy(), y_test) and np.array_equal(reference_cal.y_true.to_numpy(), y_cal)):
        raise RuntimeError("Saved prediction labels do not match")
    if not (np.allclose(p_clean, reference.predicted_probability, rtol=1e-5, atol=1e-6)
            and np.allclose(p_cal, reference_cal.p_positive, rtol=1e-5, atol=1e-6)):
        raise RuntimeError("Clean probabilities do not reproduce original experiment")
    if not np.array_equal((p_clean >= .5).astype(int), reference.y_pred.to_numpy()):
        raise RuntimeError("Baseline decisions differ")
    for a in ALPHAS:
        saved = pd.read_csv(original / f"conformal/predictions_alpha_{a}.csv")
        if not np.isclose(thresholds[a], historic["conformal_score_thresholds"][str(a)], rtol=1e-5, atol=1e-6):
            raise RuntimeError("Conformal threshold differs from original")
        _, decisions, covered = evaluate(p_clean, y_test, prediction_sets(p_clean, thresholds[a]), .5)
        if not (np.array_equal(decisions, saved.decision.to_numpy()) and np.array_equal(covered, saved.covered.to_numpy())):
            raise RuntimeError("Conformal decisions or coverage differ")
    print("PASS: original hashes, splits, probabilities and conformal decisions", flush=True)
    # Exact old one-event experiment, preserving its seed, ordering and implementation.
    legacy_rng = np.random.default_rng(42)
    legacy = np.empty_like(X_test)
    arrays = {name: np.empty((args.trials, *X_test.shape), dtype=np.float32) for name in CONDITIONS}
    event_rows, inventory, raw_hashes = [], [], []
    seen = {}
    def features(stitched, row):
        if stitched is None:
            raise RuntimeError(f"Cleaning failed for {row.kepoi_name}")
        out = pp.convert_to_fixed_length(pp.fold_lightcurve(stitched, row.period, row.epoch))
        if out is None or out.shape != (500,) or not np.isfinite(out).all():
            raise RuntimeError(f"Invalid processed input for {row.kepoi_name}")
        return out
    for i, row in test_meta.iterrows():
        folder = ROOT / "data/raw" / row.kepoi_name.replace(".", "_")
        paths = sorted(folder.glob("lightcurve_*.csv"))
        for path in paths:
            raw_hashes.append({"candidate": row.kepoi_name, "file": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)})
        raw = pp.load_target_lightcurves(str(folder))
        if not raw:
            raise RuntimeError(f"No raw curves: {row.kepoi_name}")
        clean = pp.clean_and_stitch([lc.copy() for lc in raw])
        if not np.array_equal(features(clean, row), X_test[i]):
            raise RuntimeError(f"Clean input changed: {row.kepoi_name}")
        intervals = observed_intervals(raw)
        star = int(row.kepid)
        if star in seen and not np.array_equal(seen[star], intervals):
            raise RuntimeError(f"Shared-star exposure differs for {star}; resolve before continuing")
        is_new_star = star not in seen
        seen[star] = intervals
        with np.errstate(over="ignore", under="ignore"):
            legacy[i] = features(inject_stellar_flare(clean, amplitude=.005, rise_time=RISE,
                                                     decay_time=DECAY, rng=legacy_rng), row)
        for trial in range(args.trials):
            peaks, exposure = schedules(intervals, star, trial)
            if is_new_star:
                for j, peak in enumerate(peaks):
                    event_rows.append({"kepid": star, "trial": trial, "event": j, "peak_time_days": float(peak)})
            for name, (amplitude, count, stage) in CONDITIONS.items():
                selected = peaks[:1] if count == "single" else peaks
                if stage == "pre":
                    changed = pp.clean_and_stitch([inject(lc, selected, amplitude) for lc in raw])
                else:
                    changed = inject(clean, selected, amplitude)
                arrays[name][trial, i] = features(changed, row)
            print(f"{i+1:02d}/30 {row.kepoi_name} | trial {trial+1}/{args.trials} | {len(peaks)} events", flush=True)
        inventory.append({"candidate": row.kepoi_name, "kepid": star, "files": len(paths),
                          "exposure_days_approx": exposure, "frequent_event_count": len(peaks)})
    # Existing flare output is a reference, not a new independent validation.
    legacy_saved = np.load(ROOT / "results/flare/X_test_flare.npy", allow_pickle=False)
    legacy_rmse = float(np.sqrt(np.mean((legacy.astype(float) - legacy_saved.astype(float)) ** 2)))
    print(f"Legacy flare reproduction RMSE: {legacy_rmse:.8g}")
    results, details = [], []
    def assess(name, trial, features_):
        p = predict(features_)
        difference = features_.astype(float) - X_test.astype(float)
        rmse = np.sqrt(np.mean(difference ** 2, axis=1))
        delta = p.astype(float) - p_clean.astype(float)
        ordinary = (p >= .5).astype(int)
        shared = {"condition": name, "trial": trial,
                  "mean_feature_rmse": float(rmse.mean()), "max_feature_rmse": float(rmse.max()),
                  "mean_abs_probability_change": float(np.abs(delta).mean()),
                  "max_abs_probability_change": float(np.abs(delta).max()),
                  "cnn_changed_count": int(np.sum(ordinary != (p_clean >= .5)))}
        for method, alpha in [("CNN", None), *(("CP", a) for a in ALPHAS)]:
            if alpha is None:
                decisions, covered, set_size = ordinary, None, np.ones(len(y_test), dtype=int)
            else:
                sets = prediction_sets(p, thresholds[alpha])
                _, decisions, covered = evaluate(p, y_test, sets, .5)
                set_size = sets.sum(axis=1)
            results.append({**shared, "method": method, "alpha": alpha, **metrics(y_test, p, decisions, covered)})
            for i, row in test_meta.iterrows():
                details.append({"condition": name, "trial": trial, "method": method, "alpha": alpha,
                                "candidate": row.kepoi_name, "kepid": int(row.kepid), "label": int(y_test[i]),
                                "p_positive": float(p[i]), "p_clean": float(p_clean[i]), "feature_rmse": float(rmse[i]),
                                "decision": int(decisions[i]), "set_size": int(set_size[i]),
                                "covered": bool(covered[i]) if covered is not None else None})
    assess("clean", 0, X_test)
    assess("legacy_seed42_post", 0, legacy)
    for name, a in arrays.items():
        for trial in range(args.trials):
            assess(name, trial, a[trial])
    out.mkdir(parents=True, exist_ok=False)
    df = pd.DataFrame(results)
    df.to_csv(out / "per_trial_metrics.csv", index=False)
    pd.DataFrame(details).to_csv(out / "per_candidate_predictions.csv", index=False)
    pd.DataFrame(inventory).to_csv(out / "observation_inventory.csv", index=False)
    pd.DataFrame(event_rows).to_csv(out / "event_schedules.csv", index=False)
    pd.DataFrame(raw_hashes).to_csv(out / "raw_file_hashes.csv", index=False)
    np.savez_compressed(out / "processed_inputs.npz", clean=X_test, legacy_seed42_post=legacy, **arrays)
    measure = [c for c in df.columns if c not in ("condition", "trial", "method", "alpha")]
    summary = df.groupby(["condition", "method", "alpha"], dropna=False, sort=False)[measure].agg(["mean", "min", "max", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    manifest = {
        "description": "Synthetic flare-shaped stress on downloaded Kepler light curves; not astrophysically calibrated",
        "seed": SEED, "trials": args.trials, "rate_per_approx_observed_day": RATE,
        "event_count_rule": "round(rate * exposure), at least one; uniformly sampled across union of observed intervals",
        "rise_days": RISE, "decay_days": DECAY, "conditions": CONDITIONS,
        "thresholds": thresholds, "original_input_hashes": hashes, "legacy_reconstruction_rmse": legacy_rmse,
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (Path(__file__).resolve(), ROOT / "src/preprocess.py", ROOT / "src/flare_noise.py", ROOT / "conformal/prediction.py", ROOT / "baseline/model.py")},
        "notes": ["Same 30 candidates from 29 stars in each trial; trials are not independent test sets.",
                  "One event schedule per star and trial; nested events and matched amplitudes across paired conditions.",
                  "Pre/post injection differs in preprocessing stage and median flux normalization reference.",
                  "Point-sampled analytic template, not integrated over cadence; overlap permitted.",
                  "Flares occur in approximate observed intervals, so the peak may fall between sample centers.",
                  "CP calibration is fixed on the original clean calibration set; coverage under shift is empirical.",
                  "Random-review control is analytic expected error at same overall decision fraction, not a trained comparator.",
                  "CNN accuracy equals CNN singleton_accuracy; CNN prediction-set coverage is not reported."],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "torch": str(torch.__version__), "lightkurve": lightkurve.__version__, "sklearn": sklearn.__version__},
    }
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print("\nMEAN RESULTS (fractions, not percentages)")
    columns = ["mean_feature_rmse", "mean_abs_probability_change", "abstention_rate", "singleton_accuracy",
               "automatic_fpr", "automatic_fnr", "automatic_tpr", "prediction_set_coverage"]
    print(df.groupby(["condition", "method", "alpha"], dropna=False, sort=False)[columns].mean().round(5).to_string())
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
