"""Generates 4-panel diagnostic dashboard for VibraGuard-AI."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vibraguard.data.bearing import compute_fault_frequencies
from vibraguard.data.cwru_loader import FaultLabel, generate_synthetic_cwru_signal
from vibraguard.dsp.fft_analyzer import FFTAnalyzer
from vibraguard.dsp.hilbert_envelope import HilbertDemodulator
from vibraguard.evaluation.benchmark import run_vibraguard_benchmark


def main() -> None:
    metrics, telem = run_vibraguard_benchmark()

    fs = 12000
    rpm = 1772.0
    fault_freqs = compute_fault_frequencies(rpm)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
    plt.subplots_adjust(hspace=0.32, wspace=0.22)

    # 1. Raw Accelerometer Waveform (Inner Race Fault with Impact Transients)
    ax1 = axs[0, 0]
    sig_ir = generate_synthetic_cwru_signal(FaultLabel.INNER_RACE, duration_s=0.1, fs=fs, rpm=rpm)
    t_sig = np.linspace(0.0, 0.1, len(sig_ir))
    ax1.plot(t_sig * 1000.0, sig_ir, color="#1f77b4", linewidth=1.0)
    ax1.set_title("Accelerometer Vibration Waveform (Inner Race Defect)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time [ms]")
    ax1.set_ylabel("Acceleration [g]")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 2. FFT Power Spectrum showing High-Frequency Resonance Band
    ax2 = axs[0, 1]
    fft_tool = FFTAnalyzer(sampling_rate_hz=fs)
    spec_res = fft_tool.analyze(sig_ir)
    mask_5k = spec_res.frequencies_hz <= 5000.0
    ax2.plot(spec_res.frequencies_hz[mask_5k], spec_res.power_spectrum[mask_5k], color="#ff7f0e", linewidth=1.0)
    ax2.set_title(
        f"FFT Power Spectrum (Parseval Error: {telem['max_parseval_error']:.2e})", fontsize=11, fontweight="bold"
    )
    ax2.set_xlabel("Frequency [Hz]")
    ax2.set_ylabel("Spectral Power")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # 3. Hilbert Envelope Demodulation Spectrum (Defect Frequency Identification)
    ax3 = axs[1, 0]
    hilbert_tool = HilbertDemodulator(sampling_rate_hz=fs)
    env_res = hilbert_tool.analyze_defect_harmonics(sig_ir, fault_freqs)
    mask_500 = env_res.envelope_freqs_hz <= 400.0
    ax3.plot(env_res.envelope_freqs_hz[mask_500], env_res.envelope_spectrum[mask_500], color="#2ca02c", linewidth=1.2)
    ax3.axvline(fault_freqs.bpfi_hz, color="#d62728", linestyle="--", label=f"BPFI = {fault_freqs.bpfi_hz:.1f} Hz")
    ax3.set_title(
        f"Hilbert Demodulated Envelope Spectrum (BPFI={fault_freqs.bpfi_hz:.1f}Hz)", fontsize=11, fontweight="bold"
    )
    ax3.set_xlabel("Envelope Frequency [Hz]")
    ax3.set_ylabel("Demodulated Amplitude")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right")

    # 4. Multi-Class Diagnostic Confusion Matrix
    ax4 = axs[1, 1]
    cm = np.array(metrics.confusion_matrix)
    _ = ax4.matshow(cm, cmap="Blues", alpha=0.85)
    class_names = ["HEALTHY", "INNER RACE", "BALL", "OUTER RACE"]
    ax4.set_xticks(range(4))
    ax4.set_yticks(range(4))
    ax4.set_xticklabels(class_names, rotation=20, fontsize=8)
    ax4.set_yticklabels(class_names, fontsize=8)
    for i in range(4):
        for j in range(4):
            ax4.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontweight="bold", fontsize=11)
    ax4.set_title(
        f"Diagnostic Confusion Matrix (Macro-F1: {metrics.macro_f1:.4f})", fontsize=11, fontweight="bold", pad=15
    )
    ax4.set_xlabel("Predicted Fault Class")
    ax4.set_ylabel("True Fault Class")

    out_dir = Path(__file__).resolve().parent.parent / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "vibraguard_dashboard.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved diagnostic dashboard to: {out_png}")


if __name__ == "__main__":
    main()
