"""Multi-resolution Discrete Wavelet Transform (DWT) and sub-band energy extractor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DWTDecompositionResult:
    """DWT sub-band decomposition coefficients and energy ratios."""

    approximation_a4: np.ndarray
    details: list[np.ndarray]  # [D1, D2, D3, D4]
    subband_energies: list[float]  # [E_D1, E_D2, E_D3, E_D4, E_A4]
    energy_ratios: list[float]  # Relative fractions summing to 1.0
    energy_conservation_error_pct: float


class DiscreteWaveletTransform:
    """4-level Discrete Wavelet Transform with Daubechies (db4) orthogonal filter bank."""

    # Standard Daubechies 4 (db4, 8-tap) lowpass scaling filter coefficients
    DB4_LP = np.array(
        [
            -0.010597401785,
            0.032883011667,
            0.030841381836,
            -0.187034811719,
            -0.027983769417,
            0.630880767930,
            0.714846570553,
            0.230377813309,
        ],
        dtype=np.float64,
    )

    def __init__(self, levels: int = 4) -> None:
        self.levels = levels
        self.h = self.DB4_LP
        # Highpass quadrature mirror filter: g[k] = (-1)^k * h[L - 1 - k]
        L = len(self.h)
        self.g = np.array([((-1) ** k) * self.h[L - 1 - k] for k in range(L)], dtype=np.float64)

    def _dwt_step(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Single-level orthogonal sub-band analysis with periodic circular decimation."""
        N = len(x)
        L = len(self.h)
        half_N = N // 2

        # Fast periodic circular inner products with stride 2
        # x_circ = periodic extension
        x_ext = np.concatenate([x, x[:L]])
        approx = np.array([np.dot(self.h, x_ext[2 * i : 2 * i + L]) for i in range(half_N)], dtype=np.float64)
        detail = np.array([np.dot(self.g, x_ext[2 * i : 2 * i + L]) for i in range(half_N)], dtype=np.float64)
        return approx, detail

    def decompose(self, x: np.ndarray) -> DWTDecompositionResult:
        """Execute multi-level DWT decomposition up to self.levels."""
        curr_approx = x.copy()
        details = []
        subband_energies = []

        total_input_energy = float(np.sum(x**2))

        for _ in range(self.levels):
            curr_approx, d_k = self._dwt_step(curr_approx)
            details.append(d_k)
            subband_energies.append(float(np.sum(d_k**2)))

        # Add final approximation energy
        subband_energies.append(float(np.sum(curr_approx**2)))

        total_subband_energy = sum(subband_energies)
        energy_ratios = [e / max(1e-9, total_subband_energy) for e in subband_energies]

        # Calculate energy difference due to boundary filter decimation
        energy_err_pct = abs(total_input_energy - total_subband_energy) / max(1e-9, total_input_energy) * 100.0

        return DWTDecompositionResult(
            approximation_a4=curr_approx,
            details=details,
            subband_energies=subband_energies,
            energy_ratios=energy_ratios,
            energy_conservation_error_pct=energy_err_pct,
        )
