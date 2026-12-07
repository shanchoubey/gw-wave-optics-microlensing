"""Matched-filter mismatch, Fisher Information Matrix, and Bayesian likelihood."""

from typing import Callable, Dict, Sequence, Tuple
import numpy as np
from src.psd import inner_product


def compute_mismatch(
    h1: np.ndarray,
    h2: np.ndarray,
    f: np.ndarray,
    psd: np.ndarray,
    pad_factor: int = 16,
) -> float:
    """
    Compute the noise-weighted mismatch between two frequency-domain waveforms,
    maximized over coalescence time t_c (via zero-padded FFT) and phase phi_c:

        M = 1 - max_{t_c, phi_c} <h1 | h2> / sqrt(<h1 | h1> <h2 | h2>)

    Assumes `f` is uniformly spaced (df = f[1] - f[0]).
    """
    df = float(f[1] - f[0])
    norm1 = np.sqrt(4.0 * df * np.sum(np.abs(h1) ** 2 / psd))
    norm2 = np.sqrt(4.0 * df * np.sum(np.abs(h2) ** 2 / psd))
    if norm1 == 0.0 or norm2 == 0.0:
        return 1.0

    z = (h1 * np.conj(h2)) / psd
    n_fft = int(2 ** np.ceil(np.log2(len(z) * pad_factor)))
    overlap_series = 4.0 * df * np.abs(np.fft.ifft(z, n=n_fft) * n_fft)
    match = float(np.max(overlap_series) / (norm1 * norm2))
    return float(np.clip(1.0 - match, 0.0, 1.0))


def fisher_matrix(
    waveform_fn: Callable[[np.ndarray], np.ndarray],
    theta0: Sequence[float],
    f: np.ndarray,
    psd: np.ndarray,
    rel_step: float = 1e-4,
    abs_step: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Fisher Information Matrix Gamma_ij = <dh/dtheta_i | dh/dtheta_j>
    using central finite differences around `theta0`.

    Parameters
    ----------
    waveform_fn : callable
        Function taking parameter vector `theta` and returning h_tilde(f).
    theta0 : sequence of float
        Fiducial parameter values.
    f, psd : np.ndarray
        Frequency grid [Hz] and one-sided noise PSD [Hz^-1].

    Returns
    -------
    gamma : np.ndarray
        Fisher matrix (N x N).
    cov : np.ndarray
        Covariance matrix Gamma^-1 (N x N).
    sigma : np.ndarray
        1-sigma marginalized parameter uncertainties sqrt(diag(cov)).
    """
    theta0 = np.asarray(theta0, dtype=float)
    n_dim = len(theta0)
    derivs = []

    for i in range(n_dim):
        step = max(abs(theta0[i]) * rel_step, abs_step)
        t_plus = theta0.copy()
        t_minus = theta0.copy()
        t_plus[i] += step
        t_minus[i] -= step
        dh = (waveform_fn(t_plus) - waveform_fn(t_minus)) / (2.0 * step)
        derivs.append(dh)

    gamma = np.zeros((n_dim, n_dim), dtype=float)
    for i in range(n_dim):
        for j in range(i, n_dim):
            val = inner_product(derivs[i], derivs[j], f, psd)
            gamma[i, j] = val
            gamma[j, i] = val

    cov = np.linalg.pinv(gamma)
    sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return gamma, cov, sigma


def gaussian_log_likelihood(
    data: np.ndarray,
    model: np.ndarray,
    f: np.ndarray,
    psd: np.ndarray,
) -> float:
    """
    Standard stationary Gaussian GW log-likelihood:
        log L(d | theta) = -0.5 * <d - h(theta) | d - h(theta)>
    """
    residual = data - model
    return -0.5 * inner_product(residual, residual, f, psd)


def distinguishability_threshold(snr: float, n_params: int = 2) -> float:
    """
    Lindblom (2008) / Chatziioannou criterion for distinguishing two waveforms:
        M_crit ~ n_params / (2 * SNR^2)
    """
    return float(n_params / (2.0 * snr**2))