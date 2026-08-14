"""Unit and invariant tests for Discrete Wavelet Transform (DWT)."""

from __future__ import annotations

import numpy as np
from vibraguard.dsp.wavelet_dwt import DiscreteWaveletTransform


def test_dwt_energy_conservation_boundary_tolerance() -> None:
    """Invariant: Total sub-band energy approximates input energy within boundary decimation tolerance (<= 3.5%)."""
    dwt = DiscreteWaveletTransform(levels=4)
    rng = np.random.default_rng(123)

    for _ in range(15):
        x = rng.normal(0.0, 1.0, 1024)
        res = dwt.decompose(x)

        assert res.energy_conservation_error_pct <= 3.5
        assert len(res.details) == 4
        assert np.isclose(sum(res.energy_ratios), 1.0, atol=1e-5)


def test_dwt_subband_length_decimation() -> None:
    dwt = DiscreteWaveletTransform(levels=4)
    x = np.ones(1024)
    res = dwt.decompose(x)

    # 1024 -> D1 ~ 512, D2 ~ 256, D3 ~ 128, D4 ~ 64, A4 ~ 64
    assert len(res.details[0]) >= 512
    assert len(res.approximation_a4) >= 64
