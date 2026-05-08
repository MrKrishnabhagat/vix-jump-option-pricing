"""
VIX Option Pricing With Detected Jumps
=======================================
Implementation of Guo, Huang & Tong (2025/2026),
Journal of Futures Markets, 46, 138-156.

Modules
-------
jump_detection      : Z-test (Andersen et al. 2007) & Mancini (2009)
har_rv_jump         : HAR-RV-Jump model + MGF backward recursion
competing_models    : HAR-HNG, HAR-RV, HAR-GARV
option_pricing      : Fourier inversion call price (Proposition 2)
parameter_estimation: RMSE-minimisation calibration
data_utils          : Synthetic data generation & loaders
benchmarking        : RMSE / MAE / MAPE table reproduction
"""
