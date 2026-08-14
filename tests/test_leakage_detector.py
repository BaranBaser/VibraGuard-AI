"""Unit tests for zero-leakage dataset verification and provenance audit."""

from __future__ import annotations

import numpy as np
from vibraguard.data.cwru_loader import create_zero_leakage_dataset


def test_zero_leakage_dataset_partitioning() -> None:
    """Invariant: Train and Test window segments must be completely disjoint (zero data leakage)."""
    X_train, y_train, X_test, y_test, manifest = create_zero_leakage_dataset(window_len=1024, fs=12000, seed=42)

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert manifest.zero_leakage_verified is True
    assert len(manifest.dataset_hash) == 64

    # Class balance check: all 4 classes present in both splits
    assert len(np.unique(y_train)) == 4
    assert len(np.unique(y_test)) == 4


def test_dataset_reproducibility_same_seed() -> None:
    _, _, _, _, m1 = create_zero_leakage_dataset(seed=42)
    _, _, _, _, m2 = create_zero_leakage_dataset(seed=42)
    assert m1.dataset_hash == m2.dataset_hash
