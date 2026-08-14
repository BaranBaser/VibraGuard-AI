"""FFT spectral analysis and Parseval energy conservation verifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralAnalysisResult:
    """FFT spectral features and Parseval energy verification."""

    frequencies_hz: np.ndarray
    magnitude_spectrum: np.ndarray
    power_spectrum: np.ndarray
    time_domain_energy: float
    frequency_domain_energy: float
    parseval_error_relative: float
    spectral_centroid_hz: float
    dominant_frequency_hz: float


class FFTAnalyzer:
    """Computes Fourier spectra and verifies Parseval energy conservation invariants."""

    def __init__(self, sampling_rate_hz: int = 12000) -> None:
        self.fs = sampling_rate_hz

    def analyze(self, x: np.ndarray) -> SpectralAnalysisResult:
        """Compute one-sided FFT spectrum and verify Parseval energy equality."""
        N = len(x)
        if N == 0:
            raise ValueError("Input array x cannot be empty.")

        # Time-domain energy: sum(x^2)
        e_time = float(np.sum(x**2))

        # Full two-sided complex FFT
        X_full = np.fft.fft(x)

        # Parseval theorem: sum(x^2) == (1/N) * sum(|X|^2)
        e_freq = float((1.0 / N) * np.sum(np.abs(X_full) ** 2))
        parseval_err = abs(e_time - e_freq) / max(1e-9, e_time)

        # One-sided spectrum for feature extraction
        half_N = N // 2 + 1
        freqs = np.linspace(0.0, self.fs / 2.0, half_N)
        mag_spec = np.abs(X_full[:half_N]) / N
        mag_spec[1:-1] *= 2.0  # Double AC power for one-sided representation
        pwr_spec = mag_spec**2

        # Spectral Centroid: sum(f * P(f)) / sum(P(f))
        total_pwr = np.sum(pwr_spec)
        centroid = float(np.sum(freqs * pwr_spec) / max(1e-9, total_pwr))

        # Dominant frequency
        dom_idx = int(np.argmax(pwr_spec[1:])) + 1
        dom_freq = float(freqs[dom_idx])

        return SpectralAnalysisResult(
            frequencies_hz=freqs,
            magnitude_spectrum=mag_spec,
            power_spectrum=pwr_spec,
            time_domain_energy=e_time,
            frequency_domain_energy=e_freq,
            parseval_error_relative=parseval_err,
            spectral_centroid_hz=centroid,
            dominant_frequency_hz=dom_freq,
        )
