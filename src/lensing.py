"""Wave-optics and geometric-optics gravitational microlensing (point-mass lens).

Reference: R. Takahashi & T. Nakamura, ApJ 595, 1039 (2003).
"""

from typing import Union
import numpy as np
import mpmath as mp
from src.constants import PI, T_SUN


def dimensionless_frequency(f: np.ndarray, m_lz: float) -> np.ndarray:
    """
    Convert GW frequency f [Hz] and redshifted lens mass M_Lz [M_sun]
    to dimensionless frequency w = 8 * pi * G * M_Lz * f / c^3.
    """
    return 8.0 * PI * (m_lz * T_SUN) * np.asarray(f, dtype=float)


def _phi_m(y: float) -> float:
    """Minimum Fermat potential phi_m(y) for the primary (+) image."""
    xm = 0.5 * (y + np.sqrt(y**2 + 4.0))
    return 0.5 * (xm - y) ** 2 - np.log(xm)


def geometric_amplification(w: np.ndarray, y: float) -> np.ndarray:
    """
    Geometric-optics amplification factor F_geo(w, y) valid for w >> 1.
    Includes interference between the Type I (+) and Type II (-) images.
    """
    w = np.asarray(w, dtype=float)
    root = np.sqrt(y**2 + 4.0)
    mu_plus = 0.5 + (y**2 + 2.0) / (2.0 * y * root)
    mu_minus = np.abs(0.5 - (y**2 + 2.0) / (2.0 * y * root))
    delta_td = 0.5 * y * root + np.log((root + y) / (root - y))
    return np.sqrt(mu_plus) - 1j * np.sqrt(mu_minus) * np.exp(1j * w * delta_td)


def _wave_optics_scalar(w: float, y: float) -> complex:
    """
    Exact wave-optics amplification factor F(w, y) for a single scalar w.
    Uses log-gamma to cancel exponential overflow/underflow between
    exp(pi * w / 4) and Gamma(1 - i * w / 2).
    """
    if w <= 0.0:
        return 1.0 + 0.0j
    pm = _phi_m(y)
    exponent = mp.mpf(mp.pi) * w / 4.0 + 1j * (w / 2.0) * (mp.log(w / 2.0) - 2.0 * pm)
    lg = mp.loggamma(1.0 - 1j * w / 2.0)
    hyp = mp.hyp1f1(1j * w / 2.0, 1.0, 1j * w * (y**2) / 2.0)
    return complex(mp.exp(exponent + lg) * hyp)


def amplification_factor(
    f: Union[float, np.ndarray],
    m_lz: float,
    y: float,
    w_switch: float = 100.0,
) -> np.ndarray:
    """
    Compute the point-mass microlensing amplification factor F(w, y)
    across a frequency array f [Hz].

    Uses exact wave optics (mpmath.hyp1f1) for w <= w_switch and stitches
    smoothly onto the fast geometric-optics limit for w > w_switch.
    """
    if y <= 0.0:
        raise ValueError("Impact parameter y must be strictly positive (y > 0).")
    if m_lz <= 0.0:
        return np.ones_like(np.asarray(f, dtype=float), dtype=np.complex128)

    w = dimensionless_frequency(f, m_lz)
    scalar_input = w.ndim == 0
    w_1d = np.atleast_1d(w)

    F = np.empty_like(w_1d, dtype=np.complex128)
    wave_mask = w_1d <= w_switch
    geo_mask = ~wave_mask

    if np.any(wave_mask):
        F[wave_mask] = [_wave_optics_scalar(float(wi), float(y)) for wi in w_1d[wave_mask]]
    if np.any(geo_mask):
        F[geo_mask] = geometric_amplification(w_1d[geo_mask], float(y))

    return F[0] if scalar_input else F


def lensed_waveform(
    f: np.ndarray,
    h_unlensed: np.ndarray,
    m_lz: float,
    y: float,
    w_switch: float = 100.0,
) -> np.ndarray:
    """Return the microlensed frequency-domain waveform h_L(f) = F(w, y) * h(f)."""
    return amplification_factor(f, m_lz, y, w_switch=w_switch) * h_unlensed