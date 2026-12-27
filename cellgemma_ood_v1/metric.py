"""Scoring for the CellGemma out-of-domain test.

Nothing here touches CellGemma. These are the baseline and the metric, kept
separate so they can be unit-tested without a GPU or a model download.
"""
import numpy as np


def true_delta(expr_pert, expr_ctrl):
    """Measured differential expression: mean(perturbed) - mean(control).

    expr_pert, expr_ctrl: (n_cells, n_genes) arrays for one perturbation.
    Returns (n_genes,).
    """
    return np.asarray(expr_pert).mean(axis=0) - np.asarray(expr_ctrl).mean(axis=0)


def mean_shift_baseline(deltas, held_out):
    """CellGemma's own baseline: the average response across perturbations.

    Leave-one-out, so the held-out perturbation never informs its own baseline.
    deltas: (n_perturbations, n_genes). held_out: index into that.
    """
    deltas = np.asarray(deltas)
    if deltas.shape[0] < 2:
        raise ValueError("need at least 2 perturbations to form a mean shift")
    keep = np.ones(deltas.shape[0], dtype=bool)
    keep[held_out] = False
    return deltas[keep].mean(axis=0)


def pearson_delta(pred, true):
    """Pearson r between predicted and measured differential expression.

    The paper's metric, so results are comparable to its 0.16-0.76 range.
    Returns nan when either vector is constant.
    """
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    if pred.std() == 0 or true.std() == 0:
        return float("nan")
    return float(np.corrcoef(pred, true)[0, 1])


def evaluate(deltas, predictions):
    """Per-perturbation model score, baseline score, and the margin between.

    deltas: (n_perturbations, n_genes) measured.
    predictions: (n_perturbations, n_genes) from CellGemma.
    Returns dict with per-perturbation arrays and the summary the protocol scores.
    """
    deltas = np.asarray(deltas, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if deltas.shape != predictions.shape:
        raise ValueError(f"shape mismatch: {deltas.shape} vs {predictions.shape}")
    n = deltas.shape[0]
    model_r = np.array([pearson_delta(predictions[i], deltas[i]) for i in range(n)])
    base_r = np.array([pearson_delta(mean_shift_baseline(deltas, i), deltas[i])
                       for i in range(n)])
    margin = model_r - base_r
    return {
        "n_perturbations": n,
        "model_r": model_r,
        "baseline_r": base_r,
        "margin": margin,
        "median_model_r": float(np.nanmedian(model_r)),
        "median_baseline_r": float(np.nanmedian(base_r)),
        "median_margin": float(np.nanmedian(margin)),
    }


# The smallest margin CellGemma reports for itself anywhere in the model
# card's benchmark table (Tahoe unseen cell line, SciPlex unseen pert./cell).
PASS_MARGIN = 0.14


def verdict(summary, wilcoxon_p):
    """The pass marks, fixed in PROTOCOL.md before any run."""
    m = summary["median_margin"]
    if not np.isfinite(m) or m <= 0:
        return "FAIL"
    if m < PASS_MARGIN:
        return "WEAK"
    if wilcoxon_p is not None and wilcoxon_p < 0.05:
        return "PASS"
    return "WEAK"
