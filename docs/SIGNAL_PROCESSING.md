# Signal Processing & Feature Engineering: VibraGuard-AI

## 1. 18-Dimensional Multi-Domain Feature Vector

| Feature Index | Feature Name | Domain | Formula / Definition | Physical Interpretation |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `RMS` | Time | $\sqrt{\frac{1}{N}\sum x_i^2}$ | Overall vibration energy |
| **1** | `Peak` | Time | $\max(|x_i|)$ | Extreme impact severity |
| **2** | `Crest Factor` | Time | $\frac{\text{Peak}}{\text{RMS}}$ | Impulsiveness of waveform |
| **3** | `Kurtosis` | Time | $\frac{\frac{1}{N}\sum(x_i-\mu)^4}{\sigma^4}$ | Tail heaviness / sharp defect impacts |
| **4** | `Skewness` | Time | $\frac{\frac{1}{N}\sum(x_i-\mu)^3}{\sigma^3}$ | Asymmetry of vibration pulse distribution |
| **5** | `Shape Factor` | Time | $\frac{\text{RMS}}{\frac{1}{N}\sum|x_i|}$ | Waveform contour shape |
| **6** | `Spectral Centroid` | Frequency | $\frac{\sum f_k P(f_k)}{\sum P(f_k)}$ | Spectral mass center frequency |
| **7** | `Dominant Frequency` | Frequency | $\text{argmax}_{f}(P(f))$ | Primary machine resonance peak |
| **8** | `Spectral Energy` | Frequency | $\sum P(f_k)$ | Total AC frequency energy |
| **9** | `BPFO Energy` | Envelope | $\int_{\text{BPFO}-\Delta}^{\text{BPFO}+\Delta} S_{env}(f) df$ | Outer race defect severity |
| **10** | `BPFI Energy` | Envelope | $\int_{\text{BPFI}-\Delta}^{\text{BPFI}+\Delta} S_{env}(f) df$ | Inner race defect severity |
| **11** | `BSF Energy` | Envelope | $\int_{\text{BSF}-\Delta}^{\text{BSF}+\Delta} S_{env}(f) df$ | Ball spinning fault severity |
| **12** | `FTF Energy` | Envelope | $\int_{\text{FTF}-\Delta}^{\text{FTF}+\Delta} S_{env}(f) df$ | Cage defect severity |
| **13..16** | `DWT D1..D4 Ratio` | Wavelet | $\frac{E_{D_i}}{\sum E}$ | Detail sub-band energy fractions |
| **17** | `DWT A4 Ratio` | Wavelet | $\frac{E_{A_4}}{\sum E}$ | Low-frequency approximation energy |
