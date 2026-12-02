"""Compare clean-only vs shift-matched conformal calibration under test-time noise.

Run from the repository root:
    python noise_recalibration_experiment.py

Uses the frozen original_v1 CNN, original_v1 saved calibration/test arrays,
and no test labels for fitting. Results are written to results/recalibration_v1/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from baseline.model import BaselineCNN
from conformal.prediction import calibrate, prediction_sets, evaluate

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / 'results' / 'original_v1' / 'dataset_snapshot'
MODEL = ROOT / 'results' / 'baseline' / 'baseline_cnn.pt'
OUT = ROOT / 'results' / 'recalibration_v1'
NOISE_STDS = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
REPEATS = 50
ALPHA = 0.10
SEED = 20261202


def predict(model, x):
    with torch.no_grad():
        batches = []
        for start in range(0, len(x), 128):
            t = torch.from_numpy(np.ascontiguousarray(x[start:start + 128], dtype=np.float32)).unsqueeze(1)
            batches.append(torch.sigmoid(model(t)).detach().cpu().numpy().reshape(-1))
    return np.concatenate(batches).astype(float)


def score(model, p_test, y_test, threshold, mode, sigma, trial, p_baseline=None):
    prediction_set = prediction_sets(p_test, threshold)
    m, decisions, covered = evaluate(p_test, y_test, prediction_set)
    cp = m['conformal']
    return {
        'sigma': sigma, 'trial': trial, 'method': mode,
        'threshold': float(threshold) if np.isfinite(threshold) else None,
        'coverage': cp['coverage'], 'abstention_rate': cp['abstention_rate'],
        'false_positive_rate': cp['false_positive_rate_all_negatives'],
        'singleton_accuracy': cp['singleton_accuracy'],
        'n_decided': cp['singleton_count'], 'false_positives': cp['false_positive_count'],
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    xcal = np.load(SNAPSHOT / 'X_cal.npy', allow_pickle=False)
    ycal = np.load(SNAPSHOT / 'y_cal.npy', allow_pickle=False).astype(int)
    xtest = np.load(SNAPSHOT / 'X_test.npy', allow_pickle=False)
    ytest = np.load(SNAPSHOT / 'y_test.npy', allow_pickle=False).astype(int)
    assert xcal.shape[1] == xtest.shape[1] == 500
    assert len(xcal) == len(ycal) == 20 and len(xtest) == len(ytest) == 30
    ckpt = torch.load(MODEL, map_location='cpu', weights_only=True)
    model = BaselineCNN()
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    cal_clean_p = predict(model, xcal)
    clean_q, _, _ = calibrate(cal_clean_p, ycal, ALPHA)
    rng = np.random.default_rng(SEED)
    results = []
    for sigma in NOISE_STDS:
        for trial in range(REPEATS):
            xcal_shifted = (xcal + rng.normal(0, sigma, xcal.shape)).astype(np.float32)
            xtest_shifted = (xtest + rng.normal(0, sigma, xtest.shape)).astype(np.float32)
            pcal_shifted = predict(model, xcal_shifted)
            ptest_shifted = predict(model, xtest_shifted)
            matched_q, _, _ = calibrate(pcal_shifted, ycal, ALPHA)
            results.append(score(model, ptest_shifted, ytest, clean_q, 'clean_calibration', sigma, trial))
            results.append(score(model, ptest_shifted, ytest, matched_q, 'shift_matched_calibration', sigma, trial))
    raw = pd.DataFrame(results)
    raw.to_csv(OUT / 'per_trial.csv', index=False)
    summary = raw.groupby(['sigma','method'], as_index=False).agg(
        coverage_mean=('coverage','mean'), coverage_sd=('coverage','std'),
        abstention_mean=('abstention_rate','mean'), abstention_sd=('abstention_rate','std'),
        fpr_mean=('false_positive_rate','mean'), fpr_sd=('false_positive_rate','std'),
        singleton_accuracy_mean=('singleton_accuracy','mean'),
        threshold_mean=('threshold','mean'),
    )
    summary.to_csv(OUT / 'summary.csv', index=False)
    (OUT / 'config.json').write_text(json.dumps({
        'seed': SEED, 'alpha': ALPHA, 'repeats': REPEATS,
        'sigmas': NOISE_STDS, 'clean_threshold': float(clean_q),
        'n_calibration': len(ycal), 'n_test': len(ytest),
        'noise': 'independent additive Gaussian on 500-point normalized curves',
        'setup': 'Frozen CNN; compare fixed original clean threshold against new threshold calibrated on independently noised calibration examples at matching test noise level; test labels never used for calibration',
    }, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), sharex=True)
    metrics = [('coverage_mean','Empirical coverage'),('abstention_mean','Abstention rate'),('fpr_mean','False-positive rate')]
    for ax, (metric, title) in zip(axes, metrics):
        for method, marker, ls in [('clean_calibration','o','-'),('shift_matched_calibration','s','--')]:
            d = summary[summary.method == method]
            ax.plot(d.sigma, d[metric]*100, marker=marker, ls=ls, linewidth=2,
                    label=('Clean calibration' if method=='clean_calibration' else 'Noise-matched calibration'))
        if metric=='coverage_mean':
            ax.axhline(90, color='gray', linewidth=1.2, linestyle=':', label='90% target')
            ax.set_ylim(75,100)
        elif metric=='abstention_mean':
            ax.set_ylim(0,100)
        else:
            ax.set_ylim(0,40)
        ax.set_title(title)
        ax.set_ylabel('Percent (%)')
        ax.set_xlabel('Noise σ (normalized flux units)')
        ax.grid(alpha=.25)
    axes[0].legend(loc='best', fontsize=8)
    fig.suptitle('Clean vs noise-matched conformal calibration (α=0.10; 50 perturbations per level)')
    fig.tight_layout()
    fig.savefig(OUT / 'recalibration_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('Saved to', OUT)

if __name__ == '__main__': main()
