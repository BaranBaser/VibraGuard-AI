"""Multi-domain vibration feature extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vibraguard.data.bearing import compute_fault_frequencies
from vibraguard.dsp.fft_analyzer import FFTAnalyzer
from vibraguard.dsp.hilbert_envelope import HilbertDemodulator
from vibraguard.dsp.wavelet_dwt import DiscreteWaveletTransform


@dataclass
class VibrationFeatureVector:
    """18-dimensional normalized vibration feature descriptor."""

    # Time-domain statistical indicators
    rms: float
    peak: float
    crest_factor: float
    kurtosis: float
    skewness: float
    shape_factor: float
    # Frequency domain spectral features
    spectral_centroid_hz: float
    dominant_freq_hz: float
    total_spectral_power: float
    # Envelope defect frequency powers
    bpfo_energy: float
    bpfi_energy: float
    bsf_energy: float
    ftf_energy: float
    # DWT subband energy ratios (db4 4-level)
    dwt_e_d1: float
    dwt_e_d2: float
    dwt_e_d3: float
    dwt_e_d4: float
    dwt_e_a4: float

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.rms,
                self.peak,
                self.crest_factor,
                self.kurtosis,
                self.skewness,
                self.shape_factor,
                self.spectral_centroid_hz,
                self.dominant_freq_hz,
                self.total_spectral_power,
                self.bpfo_energy,
                self.bpfi_energy,
                self.bsf_energy,
                self.ftf_energy,
                self.dwt_e_d1,
                self.dwt_e_d2,
                self.dwt_e_d3,
                self.dwt_e_d4,
                self.dwt_e_a4,
            ],
            dtype=np.float32,
        )


class FeatureExtractor:
    """Extracts joint time, spectral, envelope, and wavelet features from vibration windows."""

    def __init__(self, sampling_rate_hz: int = 12000, rpm: float = 1772.0) -> None:
        self.fs = sampling_rate_hz
        self.rpm = rpm
        self.fault_freqs = compute_fault_frequencies(rpm)

        self.fft_analyzer = FFTAnalyzer(sampling_rate_hz)
        self.hilbert = HilbertDemodulator(sampling_rate_hz)
        self.dwt = DiscreteWaveletTransform(levels=4)

    def extract_from_window(self, window: np.ndarray) -> VibrationFeatureVector:
        """Process a single 1D vibration window into an 18-element feature vector."""
        x = np.asarray(window, dtype=np.float64)
        N = len(x)
        if N == 0:
            raise ValueError("Input window cannot be empty.")

        # 1. Time-domain statistics
        mean_val = np.mean(x)
        std_val = np.std(x)
        rms_val = np.sqrt(np.mean(x**2))
        peak_val = np.max(np.abs(x))
        crest_factor = peak_val / max(1e-6, rms_val)

        # Higher-order central moments
        diff = x - mean_val
        kurtosis = np.mean(diff**4) / max(1e-6, std_val**4)
        skewness = np.mean(diff**3) / max(1e-6, std_val**3)
        mean_abs = np.mean(np.abs(x))
        shape_factor = rms_val / max(1e-6, mean_abs)

        # 2. Spectral features via FFT
        spec_res = self.fft_analyzer.analyze(x)

        # 3. Envelope demodulation defect harmonic energies
        env_res = self.hilbert.analyze_defect_harmonics(x, self.fault_freqs)

        # 4. Discrete Wavelet Transform energy ratios
        dwt_res = self.dwt.decompose(x)
        ratios = dwt_res.energy_ratios

        return VibrationFeatureVector(
            rms=float(rms_val),
            peak=float(peak_val),
            crest_factor=float(crest_factor),
            kurtosis=float(kurtosis),
            skewness=float(skewness),
            shape_factor=float(shape_factor),
            spectral_centroid_hz=float(spec_res.spectral_centroid_hz),
            dominant_freq_hz=float(spec_res.dominant_frequency_hz),
            total_spectral_power=float(np.sum(spec_res.power_spectrum)),
            bpfo_energy=float(env_res.bpfo_energy),
            bpfi_energy=float(env_res.bpfi_energy),
            bsf_energy=float(env_res.bsf_energy),
            ftf_energy=float(env_res.ftf_energy),
            dwt_e_d1=float(ratios[0]),
            dwt_e_d2=float(ratios[1]),
            dwt_e_d3=float(ratios[2]),
            dwt_e_d4=float(ratios[3]),
            dwt_e_a4=float(ratios[4]),
        )

    def extract_batch(self, X_windows: np.ndarray) -> np.ndarray:
        """Vectorized batch feature matrix extraction."""
        n_windows = len(X_windows)
        features = np.zeros((n_windows, 18), dtype=np.float32)
        for i in range(n_windows):
            feat_vec = self.extract_from_window(X_windows[i])
            features[i] = feat_vec.to_array()
        return features
