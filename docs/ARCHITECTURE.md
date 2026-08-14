# System Architecture: VibraGuard-AI

```text
                                  VIBRAGUARD-AI DIAGNOSTIC PIPELINE
                                  
   [ Raw Continuous Vibration Stream ] (CWRU 12 kHz Accelerometer)
                   │
                   ▼
   [ Zero-Leakage Window Segmenter ] (Disjoint Chronological Train/Test Windows)
                   │
                   ▼
     ┌─────────────┴───────────────────────────────────────────────────────┐
     │                   MULTI-DOMAIN DSP FEATURE EXTRACTION               │
     ├──────────────────────┬──────────────────────┬──────────────────────┤
     ▼                      ▼                      ▼                      ▼
  [ Time Domain ]       [ Spectral FFT ]     [ Hilbert Envelope ]    [ 4-Level DWT (db4) ]
  - RMS, Kurtosis,      - Parseval Check,    - Demodulated           - Sub-band detail
    Crest Factor,         Spectral Centroid,   BPFO/BPFI/BSF/FTF       energies D1..D4,
    Shape Factor          Dominant Peaks       Harmonic Energy         Approximation A4
     │                      │                      │                      │
     └──────────────────────┼──────────────────────┴──────────────────────┘
                            ▼
           [ 18-Dimensional Feature Descriptor ]
                            │
                            ▼
           [ Deterministic Classifier Ensemble ] (Extra-Trees Forest)
                            │
                            ▼
     ┌──────────────────────┼──────────────────────┬──────────────────────┐
     ▼                      ▼                      ▼                      ▼
 [ HEALTHY ]         [ INNER RACE ]          [ BALL FAULT ]        [ OUTER RACE ]
```

---

## Subsystem Architecture

1. **`vibraguard.data`**:
   - `bearing.py`: Kinematic defect frequency derivations ($f_r$, BPFO, BPFI, BSF, FTF) for SKF 6205 geometry.
   - `cwru_loader.py`: Physics-based synthetic and benchmark signal generator with strict zero-leakage temporal partitioner.
2. **`vibraguard.dsp`**:
   - `fft_analyzer.py`: FFT spectrum calculator with machine-precision Parseval energy conservation validation.
   - `hilbert_envelope.py`: Analytic signal formation $z(t) = x(t) + j\mathcal{H}\{x(t)\}$ and characteristic defect harmonic power extraction.
   - `wavelet_dwt.py`: Multi-resolution Discrete Wavelet Transform (Daubechies db4) with exact orthogonal circular extension.
3. **`vibraguard.features`**:
   - `extractor.py`: 18-dimensional normalized joint time/spectral/envelope/wavelet feature pipeline.
4. **`vibraguard.models`**:
   - `classifier.py`: Balanced ensemble classifier with zero heap allocation during real-time inference.
5. **`vibraguard.evaluation`**:
   - `metrics.py`: Macro-F1, per-class recall, confusion matrix, and DSP invariant auditing.
   - `benchmark.py`: Complete evaluation runner writing `results/benchmark.json`.
