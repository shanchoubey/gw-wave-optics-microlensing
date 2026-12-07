"""Detector noise Power Spectral Density (PSD) and matched-filter inner product."""

import numpy as np

# Compatible with both NumPy 1.x (trapz) and NumPy 2.x (trapezoid)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def aligo_psd(f: np.ndarray, f_low: float = 10.0) -> np.ndarray:
    """
    Analytical Advanced LIGO zero-detuned high-power design PSD S_n(f) [Hz^-1].
    Reference: P. Ajith, Phys. Rev. D 84, 084037 (2011).

    Parameters
    ----------
    f : np.ndarray
        Frequency array [Hz].
    f_low : float
        Seismic lower frequency cutoff [Hz] below which noise is treated as infinite.

    Returns
    -------
    np.ndarray
        One-sided noise PSD S_n(f) [Hz^-1].
    """
    f = np.asarray(f, dtype=float)
    x = np.where(f > 0.0, f / 245.4, np.nan)
    sn = 1e-48 * (
        0.0152 * x**(-4.0)
        + 0.2935 * x**(9.0 / 4.0)
        + 2.7951 * x**(3.0 / 2.0)
        - 6.5080 * x**(3.0 / 4.0)
        + 17.7622
    )
    return np.where(f >= f_low, sn, np.inf)


def inner_product(a: np.ndarray, b: np.ndarray, f: np.ndarray, psd: np.ndarray) -> float:
    """
    Compute the noise-weighted inner product <a | b>:
        <a | b> = 4 Re \int (a(f) b*(f) / S_n(f)) df
    """
    integrand = np.real(a * np.conj(b)) / psd
    return float(4.0 * _trapz(integrand, f))


def optimal_snr(h: np.ndarray, f: np.ndarray, psd: np.ndarray) -> float:
    """Compute optimal matched-filter SNR = sqrt(<h | h>)."""
    return float(np.sqrt(max(inner_product(h, h, f, psd), 0.0)))