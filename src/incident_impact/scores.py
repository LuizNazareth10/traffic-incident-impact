import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

RESAMPLES = 2000


def best_f1_threshold(y, p):
    """Chosen on the out-of-fold predictions of the training days."""
    options = np.unique(np.quantile(p, np.linspace(0.5, 0.99, 99)))
    return float(options[int(np.argmax([f1_score(y, p >= c, zero_division=0) for c in options]))])


def class_scores(y, p, threshold):
    d = p >= threshold
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "accuracy": float((d == y).mean()),
        "balanced_accuracy": balanced_accuracy_score(y, d),
        "precision": precision_score(y, d, zero_division=0),
        "recall": recall_score(y, d, zero_division=0),
        "f1": f1_score(y, d, zero_division=0),
        "threshold": threshold,
    }


def value_scores(y, p):
    p = np.clip(p, 0, None)
    return {
        "mae": mean_absolute_error(y, p),
        "median_error": median_absolute_error(y, p),
        "r2_log": r2_score(np.log1p(y), np.log1p(p)),
        "within_2x": float(np.mean((p <= 2 * y) & (p >= y / 2))),
    }


def minus_log_error(y, p):
    return -mean_absolute_error(np.log1p(y), np.log1p(np.clip(p, 0, None)))


def paired_bootstrap(y, a, b, score, seed=42):
    """a - b, with both models scored on the same resampled incidents."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    diff = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(y), len(y))
        if score in (average_precision_score, roc_auc_score) and len(np.unique(y[i])) < 2:
            continue
        diff.append(score(y[i], a[i]) - score(y[i], b[i]))
    low, high = np.percentile(diff, [2.5, 97.5])
    return {
        "difference": float(np.median(diff)),
        "low": float(low),
        "high": float(high),
    }


def day_bootstrap(y, a, b, days, score, seed=42):
    """The same, but resampling whole days, because incidents of one day are not independent."""
    rng = np.random.default_rng(seed)
    y, a, b, days = np.asarray(y), np.asarray(a), np.asarray(b), np.asarray(days)
    groups = [np.flatnonzero(days == d) for d in np.unique(days)]
    diff = []
    for _ in range(RESAMPLES):
        i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        diff.append(score(y[i], a[i]) - score(y[i], b[i]))
    low, high = np.percentile(diff, [2.5, 97.5])
    return {
        "difference": float(np.median(diff)),
        "low": float(low),
        "high": float(high),
    }


def covered(value, score, fraction):
    """Share of the total value found in the incidents with the highest score."""
    n = int(round(fraction * len(value)))
    first = np.argsort(-score, kind="stable")[:n]
    return float(value[first].sum() / value.sum())
