"""Performance evaluation metrics: Macro-F1, per-class recall, and confusion matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score


@dataclass
class ClassificationMetrics:
    """Comprehensive multi-class diagnostic evaluation results."""

    accuracy: float
    macro_f1: float
    recall_healthy: float
    recall_inner_race: float
    recall_ball: float
    recall_outer_race: float
    min_class_recall: float
    confusion_matrix: list[list[int]]


def evaluate_classifier_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    """Compute Macro-F1, individual per-class recalls, and confusion matrix."""
    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    recalls_per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()

    return ClassificationMetrics(
        accuracy=acc,
        macro_f1=macro_f1,
        recall_healthy=float(recalls_per_class[0]),
        recall_inner_race=float(recalls_per_class[1]),
        recall_ball=float(recalls_per_class[2]),
        recall_outer_race=float(recalls_per_class[3]),
        min_class_recall=float(np.min(recalls_per_class)),
        confusion_matrix=cm,
    )
