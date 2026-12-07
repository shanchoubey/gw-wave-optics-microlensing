"""Generate publication-quality figures for the GW microlensing project."""

import os
import numpy as np
import matplotlib.pyplot as plt
from src.psd import aligo_psd, optimal_snr
from src.waveform import taylorf2_waveform
from src.lensing import (
    _wave_optics_scalar,
    amplification_factor,
    dimensionless_frequency,
    geometric_amplification,
)
from src.inference import compute_mismatch, distinguishability_threshold

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})


def plot_strain_vs_psd():
    """Figure 1: Characteristic strain vs. aLIGO design amplitude spectral density."""
    f = np.linspace(15.0, 2048.0, 40000)
    psd = aligo_psd(f, f_low=10.0)
    asd = np.sqrt(psd)

    h_bbh, f_isco_bbh = taylorf2_waveform(f, 36.0, 29.0, 410.0, sky_averaged=True)
    h_bns, f_isco_bns = taylorf2_waveform(f, 1.46, 1.27, 40.0, sky_averaged=True)

    snr_bbh = optimal_snr(h_bbh, f, psd)
    snr_bns = optimal_snr(h_bns, f, psd)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.loglog(f, np.sqrt(f) * asd, color="#222222", lw=2.0, label="aLIGO Design Noise $\\sqrt{f S_n(f)}$")

    m1 = (f >= 15.0) & (f <= f_isco_bbh)
    m2 = (f >= 15.0) & (f <= f_isco_bns)
    ax.loglog(
        f[m1], 2.0 * f[m1] * np.abs(h_bbh[m1]),
        color="#1f77b4", lw=2.2,
        label=f"GW150914-like BBH (36+29 $M_\\odot$, 410 Mpc) — SNR = {snr_bbh:.1f}",
    )
    ax.loglog(
        f[m2], 2.0 * f[m2] * np.abs(h_bns[m2]),
        color="#d62728", lw=2.0,
        label=f"GW170817-like BNS (1.46+1.27 $M_\\odot$, 40 Mpc) — SNR = {snr_bns:.1f}",
    )

    ax.set_xlim(15.0, 2048.0)
    ax.set_ylim(1e-24, 5e-21)
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("Characteristic Strain $h_c(f)$")
    ax.set_title("3.5PN TaylorF2 Inspiral Signals vs. Advanced LIGO Sensitivity")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig("figures/strain_vs_psd.png", dpi=300)
    plt.close(fig)
    print("Saved figures/strain_vs_psd.png")


def plot_microlensing_amplification():
    """Figure 2: Wave-optics |F(w, y)| and frequency-domain waveform distortion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Left panel: |F(w, y)| vs dimensionless frequency w
    w_grid = np.logspace(-1.5, 2.0, 220)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for y, col in zip([0.3, 0.7, 1.5], colors):
        f_wave = np.array([_wave_optics_scalar(float(w), y) for w in w_grid])
        f_geo = geometric_amplification(w_grid, y)
        ax1.plot(w_grid, np.abs(f_wave), color=col, lw=2.0, label=f"Wave optics ($y={y}$)")
        mask_geo = w_grid >= 5.0
        ax1.plot(w_grid[mask_geo], np.abs(f_geo[mask_geo]), color=col, ls="--", lw=1.0, alpha=0.65)

    ax1.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("Dimensionless Frequency $w = 8\\pi G M_{Lz} f / c^3$")
    ax1.set_ylabel("Amplification Factor $|F(w, y)|$")
    ax1.set_title("Point-Mass Wave-Optics Amplification (Dashed: Geometric Limit)")
    ax1.grid(True, which="both", ls="--", alpha=0.35)
    ax1.legend(loc="upper left")

    # Right panel: Unlensed vs microlensed BBH waveform amplitude
    f = np.arange(20.0, 220.0, 0.5)
    h_un, f_isco = taylorf2_waveform(f, 15.0, 12.0, 400.0, sky_averaged=True)
    m = f <= f_isco
    h_len = amplification_factor(f[m], m_lz=500.0, y=0.5) * h_un[m]

    ax2.plot(f[m], 2.0 * f[m] * np.abs(h_un[m]), color="#222222", lw=2.0, ls="--", label="Unlensed BBH (15+12 $M_\\odot$)")
    ax2.plot(f[m], 2.0 * f[m] * np.abs(h_len), color="#d62728", lw=2.0, label="Microlensed ($M_{Lz}=500\\,M_\\odot$, $y=0.5$)")
    ax2.set_xlabel("Frequency $f$ [Hz]")
    ax2.set_ylabel("Characteristic Strain $2 f |\\tilde{h}(f)|$")
    ax2.set_title("Diffraction & Interference Fringes in LIGO Band")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/microlensing_waveform.png", dpi=300)
    plt.close(fig)
    print("Saved figures/microlensing_waveform.png")


def plot_detectability_map():
    """Figure 3: 2D mismatch heatmap and detectability contours across (M_Lz, y)."""
    f = np.arange(20.0, 200.0, 0.5)
    psd = aligo_psd(f)
    h_un, _ = taylorf2_waveform(f, 15.0, 12.0, 400.0, sky_averaged=True)

    m_lz_grid = np.logspace(1.3, 4.0, 28)   # 20 M_sun to 10,000 M_sun
    y_grid = np.linspace(0.2, 2.4, 18)

    # Pre-tabulate F(w, y) on a log-w grid per y for fast, accurate interpolation
    w_tab = np.logspace(-3.0, 2.0, 220)
    mismatch_map = np.zeros((len(y_grid), len(m_lz_grid)))

    for i, y in enumerate(y_grid):
        f_wave_tab = np.array([_wave_optics_scalar(float(w), float(y)) for w in w_tab])
        log_w_tab = np.log10(w_tab)

        for j, m_lz in enumerate(m_lz_grid):
            w_f = dimensionless_frequency(f, float(m_lz))
            F_vals = np.empty_like(f, dtype=np.complex128)
            wave_m = w_f <= 100.0
            geo_m = ~wave_m
            if np.any(wave_m):
                lw = np.clip(np.log10(np.maximum(w_f[wave_m], 1e-3)), -3.0, 2.0)
                re = np.interp(lw, log_w_tab, f_wave_tab.real)
                im = np.interp(lw, log_w_tab, f_wave_tab.imag)
                F_vals[wave_m] = re + 1j * im
            if np.any(geo_m):
                F_vals[geo_m] = geometric_amplification(w_f[geo_m], float(y))

            h_len = F_vals * h_un
            mismatch_map[i, j] = compute_mismatch(h_len, h_un, f, psd)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    M_mesh, Y_mesh = np.meshgrid(m_lz_grid, y_grid)
    pcm = ax.pcolormesh(
        M_mesh, Y_mesh, np.log10(np.maximum(mismatch_map, 1e-6)),
        shading="auto", cmap="inferno", vmin=-4.0, vmax=-0.5,
    )
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("$\\log_{10}(\\mathrm{Mismatch}\\ \\mathcal{M})$")

    # Overlay Lindblom detectability thresholds for SNR = 20 and SNR = 40
    m_crit_20 = distinguishability_threshold(snr=20.0, n_params=2)
    m_crit_40 = distinguishability_threshold(snr=40.0, n_params=2)
    cs = ax.contour(
        M_mesh, Y_mesh, mismatch_map,
        levels=[m_crit_40, m_crit_20],
        colors=["#00e5ff", "#ffffff"],
        linewidths=[1.8, 2.0],
        linestyles=["--", "-"],
    )
    ax.clabel(
        cs,
        fmt={m_crit_40: "Detectable (SNR=40)", m_crit_20: "Detectable (SNR=20)"},
        inline=True, fontsize=9,
    )

    ax.set_xscale("log")
    ax.set_xlabel("Redshifted Lens Mass $M_{Lz}$ [$M_\\odot$]")
    ax.set_ylabel("Dimensionless Impact Parameter $y$")
    ax.set_title("Wave-Optics Microlensing Detectability Map (15+12 $M_\\odot$ BBH, aLIGO)")
    fig.tight_layout()
    fig.savefig("figures/detectability_map.png", dpi=300)
    plt.close(fig)
    print("Saved figures/detectability_map.png")


if __name__ == "__main__":
    plot_strain_vs_psd()
    plot_microlensing_amplification()
    plot_detectability_map()
    print("All figures generated successfully!")