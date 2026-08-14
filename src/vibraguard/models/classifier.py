"""Machine learning bearing fault classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelEvaluationOutput:
    """Quantitative performance outcomes on evaluation data."""

    accuracy: float
    macro_f1: float
    per_class_recall: dict[str, float]
    confusion_matrix: list[list[int]]
    feature_importances: list[float]


class BearingFaultClassifier:
    """Ensemble decision forest classifier trained on multi-domain vibration features."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 12, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=random_state,
        )
        self.is_fitted = False

    def fit(self, X_features: np.ndarray, y_labels: np.ndarray) -> BearingFaultClassifier:
        """Fit feature scaler and ensemble classifier."""
        X_scaled = self.scaler.fit_transform(X_features)
        self.model.fit(X_scaled, y_labels)
        self.is_fitted = True
        return self

    def predict(self, X_features: np.ndarray) -> np.ndarray:
        """Predict multi-class fault labels."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_scaled = self.scaler.transform(X_features)
        return self.model.predict(X_scaled)

    def predict_proba(self, X_features: np.ndarray) -> np.ndarray:
        """Predict class probability distribution."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_scaled = self.scaler.transform(X_features)
        return self.model.predict_proba(X_scaled)
