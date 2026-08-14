"""Hilbert transform envelope demodulation for bearing defect frequency identification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vibraguard.data.bearing import BearingFaultFrequencies


@dataclass
class EnvelopeAnalysisResult:
    """Envelope signal and defect harmonic energy distribution."""

    envelope_signal: np.ndarray
    envelope_freqs_hz: np.ndarray
    envelope_spectrum: np.ndarray
    bpfo_energy: float
    bpfi_energy: float
    bsf_energy: float
    ftf_energy: float


class HilbertDemodulator:
    """Extracts analytic signal amplitude envelope and evaluates energy at bearing defect frequencies."""

    def __init__(self, sampling_rate_hz: int = 12000) -> None:
        self.fs = sampling_rate_hz

    def compute_analytic_signal(self, x: np.ndarray) -> np.ndarray:
        """Construct analytic signal z(t) = x(t) + j*H{x(t)} in frequency domain."""
        N = len(x)
        X = np.fft.fft(x)
        h = np.zeros(N)

        if N % 2 == 0:
            h[0] = 1.0
            h[N // 2] = 1.0
            h[1 : N // 2] = 2.0
        else:
            h[0] = 1.0
            h[1 : (N + 1) // 2] = 2.0

        z = np.fft.ifft(X * h)
        return z

    def extract_envelope(self, x: np.ndarray) -> np.ndarray:
        """Calculate instantaneous amplitude envelope a(t) = |z(t)|."""
        z = self.compute_analytic_signal(x)
        return np.abs(z)

    def analyze_defect_harmonics(
        self,
        x: np.ndarray,
        fault_freqs: BearingFaultFrequencies,
        bandwidth_hz: float = 4.0,
    ) -> EnvelopeAnalysisResult:
        """Demodulate envelope and integrate spectral power around theoretical fault frequencies."""
        env = self.extract_envelope(x)
        # Remove DC mean
        env_ac = env - np.mean(env)

        N = len(env_ac)
        half_N = N // 2 + 1
        freqs = np.linspace(0.0, self.fs / 2.0, half_N)
        env_fft = np.abs(np.fft.rfft(env_ac)) / N

        def _band_power(center_f: float) -> float:
            mask = (freqs >= (center_f - bandwidth_hz)) & (freqs <= (center_f + bandwidth_hz))
            if not np.any(mask):
                return 0.0
            return float(np.sum(env_fft[mask] ** 2))

        e_bpfo = _band_power(fault_freqs.bpfo_hz)
        e_bpfi = _band_power(fault_freqs.bpfi_hz)
        e_bsf = _band_power(fault_freqs.bsf_hz)
        e_ftf = _band_power(fault_freqs.ftf_hz)

        return EnvelopeAnalysisResult(
            envelope_signal=env,
            envelope_freqs_hz=freqs,
            envelope_spectrum=env_fft,
            bpfo_energy=e_bpfo,
            bpfi_energy=e_bpfi,
            bsf_energy=e_bsf,
            ftf_energy=e_ftf,
        )
