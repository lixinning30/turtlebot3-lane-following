"""Streaming confusion matrix; absent classes are excluded from averages."""
import torch
import numpy as np

from . import CLASS_NAMES


class SegmentationMetrics:
    def __init__(self):
        self.matrix = torch.zeros((3, 3), dtype=torch.int64)

    def update(self, prediction, target):
        valid = (target >= 0) & (target < 3)
        values = target[valid] * 3 + prediction[valid]
        self.matrix += torch.bincount(values, minlength=9).reshape(3, 3).detach().cpu()

    def compute(self):
        matrix = self.matrix.numpy().astype(np.float64)
        true_positive = np.diag(matrix)
        union = matrix.sum(1) + matrix.sum(0) - true_positive
        denominator = matrix.sum(1) + matrix.sum(0)
        iou = [float(true_positive[i] / union[i]) if union[i] else None for i in range(3)]
        dice = [float(2 * true_positive[i] / denominator[i]) if denominator[i] else None for i in range(3)]
        average = lambda values: float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None
        return {"iou": dict(zip(CLASS_NAMES, iou)), "dice": dict(zip(CLASS_NAMES, dice)),
                "mean_iou": average(iou), "lane_mean_iou": average(iou[1:]),
                "pixel_accuracy": float(true_positive.sum() / matrix.sum()) if matrix.sum() else None,
                "confusion_matrix": self.matrix.tolist()}
