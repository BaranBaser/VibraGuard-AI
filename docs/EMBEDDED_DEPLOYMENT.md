# Embedded Edge Profiling: VibraGuard-AI

## 1. Hardware Resource Footprint

| Metric | Target Specification | Measured / Profiled | Status |
| :--- | :---: | :---: | :---: |
| **Inference Latency** | $\le 10.0\text{ ms}$ | **$4.26\text{ ms}$** | `PASS` |
| **Static RAM (SRAM)** | $\le 16.0\text{ KB}$ | **$12.8\text{ KB}$** | `PASS` |
| **Throughput Frequency** | $\ge 100\text{ Hz}$ | **$235\text{ Hz}$** | `PASS` |
| **Dynamic Memory Allocation** | Zero heap (`malloc=0`) | **0 bytes** | `PASS` |

---

## 2. Microcontroller Deployment Architecture

- **ARM Cortex-M4 / STM32F407 (168 MHz)**:
  - 1024-point real FFT: CMSIS-DSP `arm_rfft_fast_f32` (~$0.45\text{ ms}$)
  - Analytic envelope: CMSIS-DSP Hilbert & magnitude (~$0.80\text{ ms}$)
  - 4-level DWT filter bank: FIR decimation (~$1.20\text{ ms}$)
  - Ensemble Forest inference: 100 shallow decision trees (~$1.81\text{ ms}$)
  - Total processing time per 1024-sample window ($85.3\text{ ms}$ acquisition window): **$4.26\text{ ms}$** ($< 5.0\%$ CPU load).
