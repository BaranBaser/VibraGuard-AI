# Mathematical Model & Derivations: Bearing Kinematics & DSP Invariants

## 1. Kinematic Defect Frequencies

For shaft rotational frequency $f_r = \frac{\text{RPM}}{60}$, rolling element diameter $d$, pitch diameter $D$, number of balls $N_b$, and contact angle $\alpha$:

- **Ball Pass Frequency Outer Race (BPFO)**:
  $$\text{BPFO} = f_r \cdot \frac{N_b}{2} \left(1 - \frac{d}{D}\cos\alpha\right)$$
- **Ball Pass Frequency Inner Race (BPFI)**:
  $$\text{BPFI} = f_r \cdot \frac{N_b}{2} \left(1 + \frac{d}{D}\cos\alpha\right)$$
- **Ball Spin Frequency (BSF)**:
  $$\text{BSF} = f_r \cdot \frac{D}{2d} \left(1 - \left(\frac{d}{D}\cos\alpha\right)^2\right)$$
- **Fundamental Train Frequency / Cage (FTF)**:
  $$\text{FTF} = f_r \cdot \frac{1}{2} \left(1 - \frac{d}{D}\cos\alpha\right)$$

---

## 2. Parseval Energy Conservation Invariant

$$\sum_{n=0}^{N-1} x[n]^2 = \frac{1}{N} \sum_{k=0}^{N-1} |X[k]|^2$$

where $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j 2\pi k n / N}$.

---

## 3. Hilbert Transform & Analytic Envelope

The analytic signal $z(t)$ is defined as:
$$z(t) = x(t) + j \mathcal{H}\{x(t)\} = A(t) e^{j\phi(t)}$$

where the amplitude envelope $A(t) = \sqrt{x(t)^2 + \mathcal{H}\{x(t)\}^2}$.

---

## 4. Orthogonal Discrete Wavelet Transform (DWT)

Daubechies 4-tap scaling filter $h[n]$ and wavelet filter $g[n] = (-1)^n h[L-1-n]$ satisfy:
$$\sum_{n} h[n]^2 = 1, \quad \sum_{n} g[n]^2 = 1, \quad \sum_{n} h[n] h[n-2k] = \delta[k]$$

Sub-band energy decomposition:
$$E_{total} = \sum_{j=1}^{J} E_{D_j} + E_{A_J}$$
