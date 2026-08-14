"""Unit tests for bearing defect frequency kinematic equations."""

from __future__ import annotations

import numpy as np
from vibraguard.data.bearing import BearingGeometry, compute_fault_frequencies


def test_skf_6205_characteristic_frequencies() -> None:
    """Verify calculated defect frequency multipliers against published SKF 6205 benchmarks."""
    geom = BearingGeometry(pitch_diameter_mm=39.04, ball_diameter_mm=7.94, num_balls=9, contact_angle_deg=0.0)
    rpm = 1772.0  # ~29.533 Hz shaft speed
    freqs = compute_fault_frequencies(rpm, geom)

    fr = 1772.0 / 60.0  # 29.5333 Hz

    # Theoretical multipliers: BPFO ~ 3.5848, BPFI ~ 5.4152, BSF ~ 2.3572, FTF ~ 0.3983
    assert np.isclose(freqs.shaft_freq_hz, fr, atol=1e-3)
    assert np.isclose(freqs.bpfo_hz, 3.5848 * fr, atol=0.1)
    assert np.isclose(freqs.bpfi_hz, 5.4152 * fr, atol=0.1)
    assert np.isclose(freqs.bsf_hz, 2.3572 * fr, atol=0.1)
    assert np.isclose(freqs.ftf_hz, 0.3983 * fr, atol=0.1)


def test_zero_speed_handling() -> None:
    freqs = compute_fault_frequencies(0.0)
    assert freqs.shaft_freq_hz == 0.0
    assert freqs.bpfo_hz == 0.0
