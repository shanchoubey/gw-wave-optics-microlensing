"""Automated physics validation tests for the GW microlensing pipeline."""

import numpy as np
from src.psd import aligo_psd, optimal_snr
from src.waveform import taylorf2_waveform
from src.lensing import (
    _wave_optics_scalar,
    amplification_factor,
    geometric_amplification,
    lensed_waveform,
)
from src.inference import compute_mismatch


def test_snr_inverse_distance_scaling():
    """SNR must scale inversely with luminosity distance (rho ~ 1 / D_L)."""
    f = np.linspace(20.0, 1024.0, 20000)
    psd = aligo_psd(f)
    h_near, _ = taylorf2_waveform(f, 30.0, 30.0, 200.0)
    h_far, _ = taylorf2_waveform(f, 30.0, 30.0, 400.0)
    ratio = optimal_snr(h_near, f, psd) / optimal_snr(h_far, f, psd)
    assert np.isclose(ratio, 2.0, rtol=1e-6)


def test_wave_optics_low_frequency_limit():
    """In the long-wavelength limit (w -> 0), |F(w, y)| -> 1 (no lensing)."""
    F_low = _wave_optics_scalar(1e-3, 1.0)
    assert np.isclose(abs(F_low), 1.0, atol=2e-3)


def test_wave_to_geometric_optics_convergence():
    """Wave-optics F(w, y) must converge to geometric optics at high w."""
    fw = _wave_optics_scalar(100.0, 1.0)
    fg = geometric_amplification(100.0, 1.0)
    rel_err = abs(fw - fg) / abs(fw)
    assert rel_err < 1e-3


def test_mismatch_self_and_shift_invariance():
    """Mismatch must be ~0 for identical or time/phase-shifted waveforms."""
    f = np.arange(20.0, 256.0, 0.25)
    psd = aligo_psd(f)
    h1, _ = taylorf2_waveform(f, 30.0, 25.0, 400.0, tc=0.0, phi_c=0.0)
    h2, _ = taylorf2_waveform(f, 30.0, 25.0, 400.0, tc=0.042, phi_c=1.15)
    assert compute_mismatch(h1, h1, f, psd) < 1e-10
    assert compute_mismatch(h1, h2, f, psd) < 1e-4


def test_microlensing_produces_nonzero_mismatch():
    """A 500 M_sun lens at y=0.5 should measurably distort a BBH waveform."""
    f = np.arange(20.0, 256.0, 0.25)
    psd = aligo_psd(f)
    h_un, _ = taylorf2_waveform(f, 30.0, 25.0, 400.0)
    h_len = lensed_waveform(f, h_un, m_lz=500.0, y=0.5)
    mm = compute_mismatch(h_len, h_un, f, psd)
    assert mm > 1e-3