from setuptools import setup, find_packages

setup(
    name="vix_jump_pricing",
    version="1.0.0",
    description="VIX Option Pricing With Detected Jumps — Guo, Huang & Tong (2025)",
    author="BITS Pilani ISP",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.65.0",
    ],
)
