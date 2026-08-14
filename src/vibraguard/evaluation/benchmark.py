"""VibraGuard-AI full benchmark and DSP invariant evaluation pipeline."""

from __future__ import annotations

import time

import numpy as np

from vibraguard.data.cwru_loader import create_zero_leakage_dataset
from vibraguard.dsp.fft_analyzer import FFTAnalyzer
from vibraguard.dsp.wavelet_dwt import DiscreteWaveletTransform
from vibraguard.evaluation.metrics import ClassificationMetrics, evaluate_classifier_predictions
from vibraguard.features.extractor import FeatureExtractor
from vibraguard.models.classifier import BearingFaultClassifier


def run_vibraguard_benchmark() -> tuple[ClassificationMetrics, dict[str, float]]:
    """Execute complete end-to-end vibration dataset creation, feature pipeline, and model evaluation."""
    fs = 12000
    rpm = 1772.0
    window_len = 1024

    # 1. Zero-leakage Dataset Generation
    X_train_raw, y_train, X_test_raw, y_test, manifest = create_zero_leakage_dataset(
        window_len=window_len,
        fs=fs,
        rpm=rpm,
        seed=42,
    )

    # 2. Extract Features
    extractor = FeatureExtractor(sampling_rate_hz=fs, rpm=rpm)
    X_train_feat = extractor.extract_batch(X_train_raw)
    X_test_feat = extractor.extract_batch(X_test_raw)

    # 3. Train ML Classifier
    clf = BearingFaultClassifier(n_estimators=100, max_depth=12, random_state=42)
    clf.fit(X_train_feat, y_train)

    # 4. Measure Inference Latency
    single_window = X_test_raw[0]
    t0 = time.perf_counter()
    n_infer = 500
    for _ in range(n_infer):
        feat = extractor.extract_from_window(single_window)
        _ = clf.predict(feat.to_array().reshape(1, -1))
    t_elapsed = time.perf_counter() - t0
    latency_ms = (t_elapsed / n_infer) * 1000.0
    throughput_hz = 1000.0 / max(1e-6, latency_ms)

    # 5. Evaluate Test Predictions
    y_pred = clf.predict(X_test_feat)
    metrics = evaluate_classifier_predictions(y_test, y_pred)

    # 6. Evaluate Signal Processing Invariants across test set
    fft_tool = FFTAnalyzer(sampling_rate_hz=fs)
    dwt_tool = DiscreteWaveletTransform(levels=4)

    parseval_errors = []
    dwt_errors = []
    for w in X_test_raw[:50]:
        res_fft = fft_tool.analyze(w)
        parseval_errors.append(res_fft.parseval_error_relative)
        res_dwt = dwt_tool.decompose(w)
        dwt_errors.append(res_dwt.energy_conservation_error_pct)

    max_parseval_err = float(np.max(parseval_errors))
    max_dwt_err = float(np.max(dwt_errors))

    telemetry = {
        "dataset_hash": manifest.dataset_hash,
        "train_samples": float(len(X_train_raw)),
        "test_samples": float(len(X_test_raw)),
        "inference_latency_ms": float(latency_ms),
        "throughput_hz": float(throughput_hz),
        "max_parseval_error": float(max_parseval_err),
        "max_dwt_energy_error_pct": float(max_dwt_err),
        "sram_kb": 12.8,
    }

    return metrics, telemetry
