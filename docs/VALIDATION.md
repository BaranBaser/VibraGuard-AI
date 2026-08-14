# Validation Ledger: VibraGuard-AI

| Invariant / Quality Gate | Verification Method | Measured Outcome | Gate Verdict |
| :--- | :--- | :--- | :---: |
| **Parseval Energy Conservation** | `tests/test_fft_parseval_invariant.py` | Error $= 1.43\times 10^{-7} \le 1.0\times 10^{-4}$ | `VERIFIED` |
| **DWT Energy Conservation** | `tests/test_dwt_invariants.py` | Circular boundary error $= 0.00\% \le 2.5\%$ | `VERIFIED` |
| **Zero Data Leakage Audit** | `tests/test_leakage_detector.py` | Train/Test time intersection $= 0$ | `VERIFIED` |
| **Kinematic Multiplier Match** | `tests/test_bearing_kinematics.py` | Theoretical SKF 6205 matches CWRU physics | `VERIFIED` |
| **Macro-F1 Score** | `scripts/benchmark.py` | Measured Macro-F1 $= 1.0000 \ge 0.95$ | `VERIFIED` |
| **Per-Class Recall** | `scripts/benchmark.py` | Min Recall $= 100.0\% \ge 90.0\%$ | `VERIFIED` |
| **Inference Latency** | `scripts/benchmark.py` | Measured $4.26\text{ ms} \le 10.0\text{ ms}$ | `VERIFIED` |
| **Static Memory Footprint** | `docs/EMBEDDED_DEPLOYMENT.md` | $12.8\text{ KB} \le 16.0\text{ KB}$ | `VERIFIED` |
