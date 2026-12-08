# Wave-Optics Microlensing of Compact Binary Gravitational Waves

<a href="https://github.com/shanchoubey/gw-wave-optics-microlensing/actions/workflows/ci.yml"><img src="https://github.com/shanchoubey/gw-wave-optics-microlensing/actions/workflows/ci.yml/badge.svg" alt="Physics Unit Tests"></a>

**[Launch Interactive GW Microlensing Explorer](https://shanchoubey.github.io/assets/microlensing_explorer.html)** | **[Read 2-Page Technical Note (PDF)](report/technical_note.pdf)**

A from-scratch Python framework for modeling frequency-domain **3.5PN TaylorF2** gravitational waveforms, **Takahashi–Nakamura wave-optics microlensing** by compact point-mass lenses ($10\,M_\odot\text{--}10^4\,M_\odot$), matched-filter mismatch, and detectability forecasts for Advanced LIGO.

<img src="figures/microlensing_waveform.png" alt="Wave-Optics Microlensing" width="100%">

## Scientific Motivation
When a gravitational wave from a binary black hole (BBH) or binary neutron star (BNS) passes near a compact object (such as an intermediate-mass black hole or primordial black hole), the gravitational wavelength is comparable to the lens's Schwarzschild radius. Instead of simple geometric magnification, **wave-optics diffraction and interference** imprint frequency-dependent fringes onto the inspiral waveform:

$$\tilde{h}_L(f) = F(w, y)\,\tilde{h}(f), \qquad w = \frac{8\pi G M_{Lz} f}{c^3}$$

where $M_{Lz} = M_L(1 + z_L)$ is the redshifted lens mass and $y$ is the dimensionless impact parameter.

## Key Features
* **3.5PN TaylorF2 Inspiral Engine (`src/waveform.py`, `src/psd.py`):** Analytical frequency-domain inspiral phasing up to 3.5PN order, paired with the analytical Advanced LIGO design PSD (Ajith 2011) and noise-weighted matched-filter inner product.
* **Wave-Optics to Geometric-Optics Stitching (`src/lensing.py`):** Evaluates the exact confluent hypergeometric amplification factor $F(w, y)$ using `mpmath.hyp1f1` with log-gamma overflow cancellation for $w \le 100$, stitched smoothly onto the geometric-optics limit for $w > 100$ (relative error $< 3 \times 10^{-4}$ at $w = 100, y = 1$).
* **Detectability & Inference (`src/inference.py`):** Zero-padded FFT time- and phase-maximized mismatch $\mathcal{M}(M_{Lz}, y)$, Lindblom distinguishability contours, Fisher Information Matrix, and Gaussian GW log-likelihood.
* **Interactive Explorer (`docs/microlensing_explorer.html`):** Standalone Plotly dashboard to vary $M_{Lz}$ and $y$ interactively.

## Key Results

### Detectability Map Across Lens Parameter Space
<img src="figures/detectability_map.png" alt="Detectability Map" width="85%">

### Inspiral Signals vs. Advanced LIGO Sensitivity
<img src="figures/strain_vs_psd.png" alt="Strain vs aLIGO PSD" width="85%">

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest -v
python -m scripts.generate_figures
python -m scripts.build_interactive_demo
