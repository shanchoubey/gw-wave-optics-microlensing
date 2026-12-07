"""Frequency-domain 3.5PN TaylorF2 gravitational waveform generator."""

from typing import Tuple
import numpy as np
from src.constants import C, EULER_GAMMA, MPC, PI, T_SUN


def binary_mass_params(m1: float, m2: float) -> Tuple[float, float, float]:
    """Return (total_mass, symmetric_mass_ratio eta, chirp_mass) in solar masses."""
    m_tot = m1 + m2
    eta = (m1 * m2) / (m_tot**2)
    m_chirp = m_tot * (eta ** (3.0 / 5.0))
    return m_tot, eta, m_chirp


def isco_frequency(m_tot: float) -> float:
    """Innermost stable circular orbit (ISCO) GW frequency [Hz] for total mass m_tot [M_sun]."""
    return 1.0 / (6.0**1.5 * PI * m_tot * T_SUN)


def taylorf2_waveform(
    f: np.ndarray,
    m1: float,
    m2: float,
    d_l_mpc: float,
    tc: float = 0.0,
    phi_c: float = 0.0,
    sky_averaged: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Generate a frequency-domain 3.5PN TaylorF2 inspiral waveform h_tilde(f).

    Parameters
    ----------
    f : np.ndarray
        Frequency grid [Hz].
    m1, m2 : float
        Detector-frame component masses [M_sun].
    d_l_mpc : float
        Luminosity distance [Mpc].
    tc : float
        Coalescence time [s].
    phi_c : float
        Coalescence phase [rad].
    sky_averaged : bool
        If True, applies the 2/5 sky- and orientation-averaging factor relative
        to an optimally oriented (face-on, overhead) binary.

    Returns
    -------
    h : np.ndarray (complex128)
        Frequency-domain strain h_tilde(f) [Hz^-1].
    f_isco : float
        ISCO cutoff frequency [Hz].
    """
    f = np.asarray(f, dtype=float)
    m_tot, eta, m_chirp = binary_mass_params(m1, m2)
    m_tot_sec = m_tot * T_SUN
    m_chirp_sec = m_chirp * T_SUN
    d_l_sec = (d_l_mpc * MPC) / C

    f_isco = isco_frequency(m_tot)
    mask = (f > 0.0) & (f <= f_isco)

    h = np.zeros_like(f, dtype=np.complex128)
    fm = f[mask]

    # Leading-order stationary-phase amplitude
    prefactor = np.sqrt(5.0 / 24.0) * (PI ** (-2.0 / 3.0))
    if sky_averaged:
        prefactor *= 2.0 / 5.0
    amp = prefactor * (m_chirp_sec ** (5.0 / 6.0) / d_l_sec) * (fm ** (-7.0 / 6.0))

    # Post-Newtonian orbital velocity parameter v = (pi M f)^(1/3)
    v = (PI * m_tot_sec * fm) ** (1.0 / 3.0)

    # 3.5PN TaylorF2 phase coefficients (Buonanno et al. 2009)
    psi0 = 1.0
    psi2 = (3715.0 / 756.0 + 55.0 * eta / 9.0) * v**2
    psi3 = -16.0 * PI * v**3
    psi4 = (
        15293365.0 / 508032.0
        + 27145.0 * eta / 504.0
        + 3085.0 * eta**2 / 72.0
    ) * v**4
    psi5 = (
        PI * (38645.0 / 756.0 - 65.0 * eta / 9.0) * (1.0 + 3.0 * np.log(v)) * v**5
    )
    psi6 = (
        11583231236531.0 / 4694215680.0
        - 640.0 * PI**2 / 3.0
        - 6848.0 * EULER_GAMMA / 21.0
        - 6848.0 * np.log(4.0 * v) / 21.0
        + (2255.0 * PI**2 / 12.0 - 15737765635.0 / 3048192.0) * eta
        + 76055.0 * eta**2 / 1728.0
        - 127825.0 * eta**3 / 1296.0
    ) * v**6
    psi7 = (
        PI
        * (
            77096675.0 / 254016.0
            + 378515.0 * eta / 1512.0
            - 74045.0 * eta**2 / 756.0
        )
        * v**7
    )

    psi = (
        2.0 * PI * fm * tc
        - phi_c
        - PI / 4.0
        + (3.0 / (128.0 * eta * v**5))
        * (psi0 + psi2 + psi3 + psi4 + psi5 + psi6 + psi7)
    )

    h[mask] = amp * np.exp(1j * psi)
    return h, f_isco