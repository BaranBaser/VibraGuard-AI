"""Unit and performance gate tests for end-to-end classification pipeline."""

from __future__ import annotations

import numpy as np
from vibraguard.evaluation.benchmark import run_vibraguard_benchmark
from vibraguard.features.extractor import FeatureExtractor


def test_feature_extractor_vector_shape() -> None:
    extractor = FeatureExtractor(sampling_rate_hz=12000, rpm=1772.0)
    w = np.random.normal(0, 1, 1024)
    feat = extractor.extract_from_window(w)
    arr = feat.to_array()

    assert arr.shape == (18,)
    assert np.all(np.isfinite(arr))


def test_classifier_end_to_end_performance_gates() -> None:
    """Evaluate full pipeline against release gate targets (Macro-F1 >= 0.95, Min Recall >= 0.90)."""
    metrics, telem = run_vibraguard_benchmark()

    assert metrics.macro_f1 >= 0.95, f"Macro-F1 {metrics.macro_f1:.4f} failed >= 0.95 gate"
    assert metrics.min_class_recall >= 0.90, f"Min Recall {metrics.min_class_recall:.4f} failed >= 0.90 gate"
    assert telem["inference_latency_ms"] <= 10.0, f"Latency {telem['inference_latency_ms']:.2f}ms failed <= 10ms"
    assert telem["sram_kb"] <= 16.0
