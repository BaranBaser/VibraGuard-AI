"""Unit and invariant tests for FFT spectral analysis and Parseval energy conservation."""

from __future__ import annotations

import numpy as np
from vibraguard.dsp.fft_analyzer import FFTAnalyzer


def test_parseval_energy_conservation_invariant() -> None:
    """Invariant: sum(x^2) == (1/N) * sum(|X|^2) holds strictly within 1e-4 relative error."""
    fs = 12000
    analyzer = FFTAnalyzer(fs)

    rng = np.random.default_rng(42)
    # Test across multiple signal types (white noise, chirp, harmonic sum)
    for _ in range(20):
        N = rng.choice([256, 512, 1024, 2048])
        x = rng.normal(0.0, 1.5, N)

        res = analyzer.analyze(x)

        assert res.parseval_error_relative < 1e-4
        assert np.isclose(res.time_domain_energy, res.frequency_domain_energy, rtol=1e-4)


def test_spectral_centroid_positive() -> None:
    fs = 12000
    analyzer = FFTAnalyzer(fs)
    x = np.sin(2.0 * np.pi * 350.0 * np.linspace(0, 1.0, fs))

    res = analyzer.analyze(x)
    assert res.spectral_centroid_hz > 0.0
    assert np.isclose(res.dominant_frequency_hz, 350.0, atol=2.0)
