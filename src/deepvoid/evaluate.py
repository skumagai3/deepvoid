"""Voxel-level scores.

Scores are computed from a confusion matrix, optionally restricted to a
region (the held-out slab) so that training voxels never count.

Voids are the science product, so besides the four-class scores every
result has two-class void scores (void against everything else):
``void_mcc`` and ``void_iou``.

The network's output for a voxel is the softmax of its last layer: four
non-negative numbers that sum to 1, here called class scores (the first is
the void score). They are not probabilities of anything by construction.
The void call can be made with a threshold on the void score instead of
taking the highest score; :func:`void_threshold_curve` and
:func:`best_void_threshold` choose the threshold on the validation slab.
That needs only that a higher void score means "more void-like", not that
the score is a probability. Whether a score can be read as a relative
frequency is a separate, empirical question: see :func:`void_reliability`.

Catalog-level validation (void sizes, centers, profiles) will live here too.
"""

from __future__ import annotations

import numpy as np

from .labels import CLASS_NAMES


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4,
                     mask: np.ndarray | None = None) -> np.ndarray:
    """Counts with true classes as rows and predicted classes as columns."""
    if mask is not None:
        y_true, y_pred = y_true[mask], y_pred[mask]
    idx = y_true.astype(np.int64).ravel() * n_classes + y_pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def scores(cm: np.ndarray, class_names=CLASS_NAMES) -> dict:
    """Per-class precision, recall and F1, plus accuracy, balanced accuracy and MCC.

    MCC is the multiclass generalization of Gorodkin (2004).
    """
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    true_counts, pred_counts, total = cm.sum(1), cm.sum(0), cm.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred_counts > 0, tp / pred_counts, 0.0)
        recall = np.where(true_counts > 0, tp / true_counts, 0.0)
        f1 = np.where(precision + recall > 0,
                      2 * precision * recall / (precision + recall), 0.0)
    cov_tp = tp.sum() * total - pred_counts @ true_counts
    denom = np.sqrt((total ** 2 - pred_counts @ pred_counts) *
                    (total ** 2 - true_counts @ true_counts))
    present = true_counts > 0
    out = {
        "accuracy": tp.sum() / total,
        "balanced_accuracy": recall[present].mean(),
        "mcc": cov_tp / denom if denom > 0 else 0.0,
    }
    for name, p, r, f in zip(class_names, precision, recall, f1):
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = p, r, f
    void = binary_scores(tp=cm[0, 0], fp=cm[1:, 0].sum(), fn=cm[0, 1:].sum(), tn=cm[1:, 1:].sum())
    out["void_mcc"], out["void_iou"] = void["mcc"], void["iou"]
    return {k: float(v) for k, v in out.items()}


def binary_scores(tp, fp, fn, tn) -> dict:
    """Precision, recall, F1, IoU and MCC for one class against the rest (arrays allowed)."""
    tp, fp, fn, tn = (np.asarray(v, np.float64) for v in (tp, fp, fn, tn))
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / denom, 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "mcc": mcc}


THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def void_threshold_curve(p_void: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
                         thresholds: np.ndarray = THRESHOLDS) -> dict:
    """Two-class void scores when a voxel is called void if its void score >= t, for each t.

    Uses histograms of the void score for true-void and other voxels, so it
    costs one pass over the data however many thresholds are tried.
    """
    p = p_void if mask is None else p_void[mask]
    is_void = (truth if mask is None else truth[mask]) == 0
    tp, fp, fn, tn = _threshold_counts(p, is_void, thresholds)
    return {"thresholds": thresholds, **binary_scores(tp, fp, fn, tn)}


def _threshold_counts(p, is_class, thresholds):
    """tp, fp, fn, tn at each threshold, a voxel being called the class if p >= t."""
    edges = np.concatenate([[-np.inf], thresholds, [np.inf]])
    class_hist = np.histogram(p[is_class], edges)[0]
    other_hist = np.histogram(p[~is_class], edges)[0]
    # Voxels with p >= thresholds[i] fall in bins i+1 and above.
    tp = np.cumsum(class_hist[::-1])[::-1][1:]
    fp = np.cumsum(other_hist[::-1])[::-1][1:]
    return tp, fp, is_class.sum() - tp, (~is_class).sum() - fp


# Steps of 0.005, finer near 0 and 1, where most voxels of a confident model sit.
CURVE_THRESHOLDS = np.unique(np.round(np.concatenate(
    [np.linspace(0, 1, 201), np.logspace(-4, -2.35, 25), 1 - np.logspace(-4, -2.35, 25)]), 6))


def class_threshold_curve(p: np.ndarray, truth: np.ndarray, pred: np.ndarray, c: int,
                          thresholds: np.ndarray = CURVE_THRESHOLDS) -> dict:
    """Precision-recall and ROC curves of one class against the other three.

    ``p`` is the class's score, ``truth`` and ``pred`` the true and predicted
    (highest-score) classes, all over the same voxels. At each threshold t a
    voxel counts as the class if p >= t. Returned: ``precision``, ``recall``
    (the true positive rate) and ``false_positive_rate`` at every threshold,
    ``class_share``, the share of the voxels that are the class (the precision
    of random guesses), and ``class_map``, the same three numbers for the
    highest-score prediction.
    """
    return curve_from_counts(class_threshold_counts(p, truth, pred, c, thresholds), thresholds)


def class_threshold_counts(p: np.ndarray, truth: np.ndarray, pred: np.ndarray, c: int,
                           thresholds: np.ndarray = CURVE_THRESHOLDS) -> np.ndarray:
    """The voxel counts behind :func:`class_threshold_curve`: rows tp, fp, fn, tn; one column per threshold.

    A last column holds the counts of the highest-score prediction. Counts of
    different voxels can be added, so a curve can be built up in pieces.
    """
    is_class, called = truth == c, pred == c
    tp, fp = int((called & is_class).sum()), int((called & ~is_class).sum())
    class_map = [tp, fp, int(is_class.sum()) - tp, int((~is_class).sum()) - fp]
    return np.column_stack([np.stack(_threshold_counts(p, is_class, thresholds)), class_map]).astype(np.int64)


def curve_from_counts(counts: np.ndarray, thresholds: np.ndarray = CURVE_THRESHOLDS) -> dict:
    """The curve of :func:`class_threshold_curve` from the counts of :func:`class_threshold_counts`."""
    tp, fp, fn, tn = counts
    b = binary_scores(tp, fp, fn, tn)
    n_class, n_other = int(tp[-1] + fn[-1]), int(fp[-1] + tn[-1])
    fpr = fp / max(n_other, 1)
    return {"thresholds": thresholds, "precision": b["precision"][:-1], "recall": b["recall"][:-1],
            "false_positive_rate": fpr[:-1], "class_share": n_class / max(n_class + n_other, 1),
            "class_map": {"precision": float(b["precision"][-1]), "recall": float(b["recall"][-1]),
                          "false_positive_rate": float(fpr[-1])}}


def class_threshold_curves(scores: np.ndarray, truth: np.ndarray, names=CLASS_NAMES,
                           thresholds: np.ndarray = CURVE_THRESHOLDS) -> dict:
    """:func:`class_threshold_curve` of every class, by name; ``scores`` is (..., classes)."""
    pred = scores.argmax(-1)
    return {name: class_threshold_curve(scores[..., c].astype(np.float32), truth, pred, c, thresholds)
            for c, name in enumerate(names)}


def curve_from_void_curve(curve: dict, cm) -> dict:
    """A saved void curve (``test_scores.json``) in the form of :func:`class_threshold_curve`.

    ``cm`` is the confusion matrix over the same voxels (true classes as rows).
    """
    cm = np.asarray(cm, float)
    precision, recall = np.asarray(curve["precision"], float), np.asarray(curve["recall"], float)
    n_void, n_other = cm[0].sum(), cm[1:].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        fp = np.where(precision > 0, recall * n_void * (1 - precision) / precision, 0.0)
    return {"thresholds": np.asarray(curve["thresholds"], float), "precision": precision, "recall": recall,
            "false_positive_rate": fp / n_other, "class_share": float(n_void / cm.sum()),
            "class_map": {"precision": float(cm[0, 0] / cm[:, 0].sum()), "recall": float(cm[0, 0] / n_void),
                          "false_positive_rate": float(cm[1:, 0].sum() / n_other)}}


def roc_area(curve: dict) -> float:
    """Area under the ROC curve: recall against the false positive rate (trapezoids).

    It is the chance that a voxel of the class has a higher score than a
    voxel of another class; 0.5 for a score that says nothing.
    """
    x = np.concatenate([[1.0], np.asarray(curve["false_positive_rate"], float), [0.0]])
    y = np.concatenate([[1.0], np.asarray(curve["recall"], float), [0.0]])
    return float(np.sum((x[:-1] - x[1:]) * (y[:-1] + y[1:]) / 2))


def mean_score(curve: dict) -> float:
    """The class's mean score over the voxels, from a :func:`class_threshold_curve`.

    The mean of a score between 0 and 1 is the integral over the threshold t
    of the share of voxels with a score of at least t (trapezoids). If the
    scores are calibrated it equals ``class_share``.
    """
    called = (np.asarray(curve["recall"], float) * curve["class_share"]
              + np.asarray(curve["false_positive_rate"], float) * (1 - curve["class_share"]))
    t = np.asarray(curve["thresholds"], float)
    return float(np.sum(np.diff(t) * (called[1:] + called[:-1]) / 2))


def best_void_threshold(curve: dict, objective: str = "mcc") -> float:
    """Threshold that maximizes ``objective`` (e.g. 'mcc', 'f1', 'iou') on a curve."""
    return float(curve["thresholds"][int(np.argmax(curve[objective]))])


def decide(probs: np.ndarray, void_threshold: float | None = None) -> np.ndarray:
    """Class labels from class scores (..., 4).

    Without a threshold, the class with the highest score. With one, void
    wherever the void score >= threshold, and otherwise the non-void class
    with the highest score.
    """
    if void_threshold is None:
        return probs.argmax(-1).astype(np.uint8)
    rest = probs[..., 1:].argmax(-1).astype(np.uint8) + 1
    return np.where(probs[..., 0] >= void_threshold, 0, rest).astype(np.uint8)


def average_precision(curve: dict) -> float:
    """Area under void precision as a function of recall (step rule).

    AP = sum_k (R_k - R_{k+1}) P_k over thresholds in increasing order, with
    recall 0 beyond the last threshold. Thresholds run from 0 to 1 in steps
    of 0.01, so this is exact up to that resolution of the threshold grid.
    """
    r = np.asarray(curve["recall"], float)
    p = np.asarray(curve["precision"], float)
    r_next = np.append(r[1:], 0.0)
    return float(np.sum((r - r_next) * p))


def precision_at_recall(curve: dict, recall: float) -> float:
    """Highest void precision among thresholds whose void recall is at least ``recall``.

    Read off a :func:`void_threshold_curve`; NaN if no threshold reaches
    that recall.
    """
    ok = np.asarray(curve["recall"]) >= recall
    return float(np.max(np.asarray(curve["precision"])[ok])) if ok.any() else float("nan")


def recall_at_precision(curve: dict, precision: float) -> float:
    """Highest void recall among thresholds whose void precision is at least ``precision``."""
    ok = np.asarray(curve["precision"]) >= precision
    return float(np.max(np.asarray(curve["recall"])[ok])) if ok.any() else float("nan")


def void_reliability(s_void: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
                     n_bins: int = 10) -> dict:
    """Is the void score a calibrated estimate of the void fraction?

    Voxels are grouped into ``n_bins`` equal-width bins of void score. For
    each bin: the number of voxels, their mean void score, and the fraction
    of them labelled void in the T-web mask. If the two agree in every bin,
    the void score can be read as the frequency with which voxels given that
    score are void, for this set of voxels (one simulation, one tracer
    sample); it says nothing about other data. The expected calibration
    error is ECE = sum_b (n_b / N) |fraction_void_b - mean_score_b|.
    """
    s = s_void if mask is None else s_void[mask]
    is_void = (truth if mask is None else truth[mask]) == 0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts = np.histogram(s, edges)[0].astype(np.float64)
    score_sum = np.histogram(s, edges, weights=s.astype(np.float64))[0]
    void_count = np.histogram(s[is_void], edges)[0].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_score = np.where(counts > 0, score_sum / counts, np.nan)
        frac_void = np.where(counts > 0, void_count / counts, np.nan)
    filled = counts > 0
    ece = float(np.sum(counts[filled] / counts.sum()
                       * np.abs(frac_void[filled] - mean_score[filled])))
    return {"bin_edges": edges, "counts": counts, "mean_score": mean_score,
            "fraction_void": frac_void, "ece": ece}
