# VIX Option Pricing With Detected Jumps

Implementation and stylized validation framework inspired by:

> **Guo, Huang & Tong (2026)**  
> _VIX Option Pricing With Detected Jumps_  
> Journal of Futures Markets, 46, 138–156

---

## Overview

This repository implements a simulation-based framework for studying how detected jumps improve VIX option pricing performance.

The project reproduces the paper’s core ideas using synthetic high-frequency VIX data and validates several important stylized facts related to:

- jump detection,
- realized volatility decomposition,
- HAR-based volatility persistence,
- jump intensity dynamics,
- and pricing-error improvements.

The implementation focuses on interpretability, mathematical structure, and educational clarity.

---

## Features

### Jump Detection Methods

Implemented nonparametric jump tests:

- **Andersen et al. (2007) Z-Test**
- **Mancini (2009) Threshold Method**

These methods identify:

- jump occurrence,
- jump magnitude,
- jump frequency,
- realized jump variation.

---

### Realized Volatility Decomposition

The framework decomposes realized variance into:

| Component | Meaning                          |
| --------- | -------------------------------- |
| **RBV**   | Continuous volatility component  |
| **RJV**   | Jump-driven volatility component |

This separation is the core contribution of the paper.

---

### HAR-RV-Jump Dynamics

Implements a jump-aware HAR structure with:

- daily / weekly / monthly persistence,
- stochastic volatility,
- dynamic jump intensity,
- Poisson jump process,
- RBV/RJV-driven updates.

The model structure follows the paper’s proposed HAR-RV-Jump framework.

---

### Benchmark Models

The project compares the jump-aware framework against:

- HAR-HNG
- HAR-RV
- simplified Heston-Nandi style dynamics

to evaluate pricing improvements.

---

### Validation & Benchmarking

The simulation reproduces major qualitative findings from the paper:

- Mancini detects more jumps than Z-test
- Most days contain 0 or 1 jump
- RBV exceeds RJV on average
- HAR persistence structure is preserved
- Jump-aware models reduce pricing errors
- RMSE reductions are consistent with reported results

---

# Repository Structure

```text
.
├── README.md
├── jump_detection.py
├── requirements.txt
├── setup.py
├── src
│   └── __init__.py
├── venv
└── vix_jump_validation.png
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/MrKrishnabhagat/vix-jump-option-pricing.git

cd vix-jump-option-pricing
```

Install dependencies:

```bash
pip install -r requirements.txt
```

or:

```bash
pip install .
```

---

# Requirements

- Python 3.9+
- NumPy
- SciPy
- Pandas
- Matplotlib
- tqdm

---

# Running the Project

Execute the main validation script:

```bash
python jump_detection.py
```

The script performs:

- synthetic intraday VIX simulation,
- jump detection,
- RBV/RJV decomposition,
- HAR-RV-Jump simulation,
- HAR-HNG benchmarking,
- pricing error comparison,
- visualization generation.

---

# Output

The project generates:

```text
vix_jump_validation.png
```

which contains:

- simulated log-VIX dynamics,
- RBV/RJV decomposition plots,
- jump intensity evolution,
- RMSE comparison figures,
- maturity and moneyness validation charts.

---

# Mathematical Framework

## Andersen Z-Test

\[
Z_t =
\frac{
\sqrt{M}(RV_t - RBV_t)/RV_t
}{
\sqrt{
(\pi^2/4+\pi-5)\max(1,RTQ_t/RBV_t^2)
}
}
\]

Detects whether jumps occurred on day \(t\).

---

## Mancini Threshold Method

\[
v_t = \tau M^{-0.49}\sqrt{\min(RV_t,RBV_t)}
\]

Used to identify:

- jump timing,
- jump count,
- jump magnitude.

---

## HAR-RV-Jump Dynamics

\[
y\_{t+1}
=
w

- \beta_d y_t^{(d)}
- \beta_w y_t^{(w)}
- \beta_m y_t^{(m)}
- (\lambda*1-\tfrac12)h*{z,t+1}
- (\lambda*2-\xi)h*{J,t+1}
- z\_{t+1}
- J\_{t+1}
  \]

where:

- \(h_z\) = continuous variance,
- \(h_J\) = jump intensity,
- \(J_t\) = Poisson jump process.

---

# Important Note

This repository provides a:

# Stylized Simulation-Based Validation Framework

It is **not** a full empirical replication of the paper.

The implementation validates:

- model structure,
- jump decomposition behavior,
- pricing intuition,
- persistence dynamics,
- comparative performance.

However, it does not include:

- real CBOE intraday VIX data,
- full market calibration,
- exact Fourier inversion pricing,
- complete empirical estimation procedures.

---

# References

### Primary Paper

Guo, Z., Huang, Z., & Tong, C. (2026).  
_VIX Option Pricing With Detected Jumps_.  
Journal of Futures Markets, 46, 138–156.

---

### Related Literature

- Andersen et al. (2007)
- Mancini (2009)
- Barndorff-Nielsen & Shephard (2004)
- Christoffersen et al. (2014, 2015)
- Heston & Nandi (2000)
