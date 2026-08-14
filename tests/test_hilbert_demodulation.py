"""Unit and invariant tests for Hilbert transform envelope extraction."""

from __future__ import annotations

import numpy as np
from vibraguard.dsp.hilbert_envelope import HilbertDemodulator


def test_analytic_signal_real_component_identity() -> None:
    """Invariant: Re{z(t)} must equal x(t) within numerical precision."""
    hilbert = HilbertDemodulator(sampling_rate_hz=12000)
    t = np.linspace(0.0, 0.1, 1200, endpoint=False)
    x = 2.0 * np.sin(2.0 * np.pi * 50.0 * t) + np.cos(2.0 * np.pi * 200.0 * t)

    z = hilbert.compute_analytic_signal(x)
    assert np.allclose(np.real(z), x, atol=1e-6)


def test_envelope_extraction_amplitude_bounds() -> None:
    hilbert = HilbertDemodulator(sampling_rate_hz=12000)
    t = np.linspace(0.0, 0.2, 2400, endpoint=False)
    carrier = np.sin(2.0 * np.pi * 1000.0 * t)
    modulator = 1.0 + 0.5 * np.cos(2.0 * np.pi * 30.0 * t)
    am_signal = modulator * carrier

    env = hilbert.extract_envelope(am_signal)
    # Envelope must be strictly non-negative
    assert np.all(env >= 0.0)
    # Mean of envelope should match modulation baseline
    assert np.isclose(np.mean(env), 1.0, atol=0.15)
