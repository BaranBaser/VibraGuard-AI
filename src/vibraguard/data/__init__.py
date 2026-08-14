"""Data structures, bearing kinematics, and CWRU benchmark loader."""

from vibraguard.data.bearing import BearingFaultFrequencies, BearingGeometry, compute_fault_frequencies
from vibraguard.data.cwru_loader import (
    FaultLabel,
    VibrationDatasetManifest,
    create_zero_leakage_dataset,
    generate_synthetic_cwru_signal,
)

__all__ = [
    "BearingFaultFrequencies",
    "BearingGeometry",
    "FaultLabel",
    "VibrationDatasetManifest",
    "compute_fault_frequencies",
    "create_zero_leakage_dataset",
    "generate_synthetic_cwru_signal",
]
