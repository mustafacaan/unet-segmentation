"""Pixel-level metrics from the handout, plus precision and recall."""
import numpy as np


def scores(y_true, y_pred, threshold=0.5, eps=1e-7):
    t = np.asarray(y_true) > 0.5
    p = np.asarray(y_pred) >= threshold
    tp, fp = float(np.sum(t & p)), float(np.sum(~t & p))
    fn, tn = float(np.sum(t & ~p)), float(np.sum(~t & ~p))
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "pixel_accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
    }


def evaluate(y_true, y_pred, threshold=0.5):
    """Mean of the per-image scores and the scores over all test pixels together."""
    per_image = [scores(t, p, threshold) for t, p in zip(y_true, y_pred)]
    mean = {k: float(np.mean([s[k] for s in per_image])) for k in per_image[0]}
    return per_image, mean, scores(y_true, y_pred, threshold)
