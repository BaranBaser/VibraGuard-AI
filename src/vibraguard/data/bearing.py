"""Bearing geometry and kinematic characteristic defect frequency calculator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BearingGeometry:
    """Standard kinematic geometry for deep-groove ball bearings (e.g. SKF 6205-2RS JEM)."""

    pitch_diameter_mm: float = 39.04  # Pitch diameter D [mm]
    ball_diameter_mm: float = 7.94  # Ball diameter d [mm]
    num_balls: int = 9  # Number of rolling elements Nb
    contact_angle_deg: float = 0.0  # Contact angle alpha [deg]


@dataclass
class BearingFaultFrequencies:
    """Kinematic fault characteristic frequencies for a specific rotational speed."""

    shaft_freq_hz: float  # Shaft rotational frequency fr [Hz]
    bpfo_hz: float  # Ball Pass Frequency Outer Race [Hz]
    bpfi_hz: float  # Ball Pass Frequency Inner Race [Hz]
    bsf_hz: float  # Ball Spin Frequency [Hz]
    ftf_hz: float  # Fundamental Train Frequency (Cage) [Hz]


def compute_fault_frequencies(rpm: float, geom: BearingGeometry | None = None) -> BearingFaultFrequencies:
    """Calculate theoretical defect impact frequencies from shaft speed and bearing kinematics."""
    g = geom or BearingGeometry()
    fr = rpm / 60.0
    d_D = g.ball_diameter_mm / g.pitch_diameter_mm
    cos_alpha = np.cos(np.radians(g.contact_angle_deg))

    # Characteristic kinematic equations
    bpfo = fr * (g.num_balls / 2.0) * (1.0 - d_D * cos_alpha)
    bpfi = fr * (g.num_balls / 2.0) * (1.0 + d_D * cos_alpha)
    bsf = fr * (g.pitch_diameter_mm / (2.0 * g.ball_diameter_mm)) * (1.0 - (d_D * cos_alpha) ** 2)
    ftf = fr * 0.5 * (1.0 - d_D * cos_alpha)

    return BearingFaultFrequencies(
        shaft_freq_hz=float(fr),
        bpfo_hz=float(bpfo),
        bpfi_hz=float(bpfi),
        bsf_hz=float(bsf),
        ftf_hz=float(ftf),
    )
