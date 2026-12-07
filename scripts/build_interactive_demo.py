"""Build a standalone interactive Plotly HTML demo for GitHub Pages."""

import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.psd import aligo_psd
from src.waveform import taylorf2_waveform
from src.lensing import amplification_factor
from src.inference import compute_mismatch

os.makedirs("docs", exist_ok=True)


def build_explorer():
    # Frequency grid for a 15 + 12 M_sun BBH (f_ISCO ~ 163 Hz)
    f = np.arange(20.0, 163.0, 0.5)
    psd = aligo_psd(f)
    h_un, _ = taylorf2_waveform(f, 15.0, 12.0, 400.0, sky_averaged=True)
    hc_un = 2.0 * f * np.abs(h_un)

    lens_masses = [50, 100, 200, 350, 500, 750, 1000, 1500, 2500]
    y_values = [0.3, 0.5, 1.0, 1.5]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Wave-Optics Amplification Factor |F(f)|",
            "Lensed vs. Unlensed Characteristic Strain (15+12 M☉ BBH)",
        ),
        horizontal_spacing=0.10,
    )

    # Trace 0 & 1: static reference lines (always visible)
    fig.add_trace(
        go.Scatter(
            x=f, y=np.ones_like(f),
            mode="lines",
            name="Unlensed |F| = 1",
            line=dict(color="#888888", dash="dot", width=1.5),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=f, y=hc_un,
            mode="lines",
            name="Unlensed BBH",
            line=dict(color="#cbd5e1", dash="dash", width=2.0),
        ),
        row=1, col=2,
    )

    # Pre-compute traces for every (y, M_Lz) pair
    trace_index = {}  # (yi, mi) -> (idx_F, idx_hc, mismatch)
    for yi, y in enumerate(y_values):
        for mi, m_lz in enumerate(lens_masses):
            F_vals = amplification_factor(f, float(m_lz), float(y))
            h_len = F_vals * h_un
            hc_len = 2.0 * f * np.abs(h_len)
            mm = compute_mismatch(h_len, h_un, f, psd)

            visible = (yi == 1 and mi == 4)  # Default: y=0.5, M_Lz=500 M_sun

            fig.add_trace(
                go.Scatter(
                    x=f, y=np.abs(F_vals),
                    mode="lines",
                    name="|F(f)| (Wave Optics)",
                    line=dict(color="#38bdf8", width=2.5),
                    visible=visible,
                    showlegend=False,
                ),
                row=1, col=1,
            )
            idx_F = len(fig.data) - 1

            fig.add_trace(
                go.Scatter(
                    x=f, y=hc_len,
                    mode="lines",
                    name=f"Microlensed (M_Lz={m_lz} M☉, y={y})",
                    line=dict(color="#f43f5e", width=2.5),
                    visible=visible,
                ),
                row=1, col=2,
            )
            idx_hc = len(fig.data) - 1
            trace_index[(yi, mi)] = (idx_F, idx_hc, mm)

    total_traces = len(fig.data)

    def make_visibility(yi, mi):
        vis = [False] * total_traces
        vis[0] = True
        vis[1] = True
        idx_F, idx_hc, _ = trace_index[(yi, mi)]
        vis[idx_F] = True
        vis[idx_hc] = True
        return vis

    # Build slider steps for default y=0.5 (yi=1) + dropdown buttons for y
    def build_slider_steps(yi):
        steps = []
        y = y_values[yi]
        for mi, m_lz in enumerate(lens_masses):
            _, _, mm = trace_index[(yi, mi)]
            steps.append(dict(
                method="update",
                label=f"{m_lz} M☉",
                args=[
                    {"visible": make_visibility(yi, mi)},
                    {
                        "title.text": (
                            f"Interactive GW Microlensing Explorer  |  "
                            f"M_Lz = {m_lz} M☉,  y = {y}  →  Mismatch M = {mm:.4f}"
                        )
                    },
                ],
            ))
        return steps

    # Dropdown menu to switch impact parameter y (rebuilds the active slider for that y)
    y_buttons = []
    for yi, y in enumerate(y_values):
        default_mi = 4  # 500 M_sun
        _, _, mm = trace_index[(yi, default_mi)]
        y_buttons.append(dict(
            label=f"Impact Parameter y = {y}",
            method="update",
            args=[
                {"visible": make_visibility(yi, default_mi)},
                {
                    "title.text": (
                        f"Interactive GW Microlensing Explorer  |  "
                        f"M_Lz = {lens_masses[default_mi]} M☉,  y = {y}  →  Mismatch M = {mm:.4f}"
                    ),
                    "sliders[0].steps": build_slider_steps(yi),
                    "sliders[0].active": default_mi,
                },
            ],
        ))

    _, _, init_mm = trace_index[(1, 4)]
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#e2e8f0"),
        height=560,
        margin=dict(l=60, r=30, t=145, b=95),
        title=dict(
            text=(
                f"Interactive GW Microlensing Explorer  |  "
                f"M_Lz = 500 M☉,  y = 0.5  →  Mismatch M = {init_mm:.4f}"
            ),
            x=0.5,
            y=0.96,
            yanchor="top",
            font=dict(size=14),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=1.18,
            xanchor="right",
            x=1.0,
        ),
        updatemenus=[dict(
            buttons=y_buttons,
            direction="down",
            showactive=True,
            active=1,
            x=0.0, xanchor="left",
            y=1.20, yanchor="top",
            bgcolor="#1e293b",
            bordercolor="#38bdf8",
            font=dict(color="#e2e8f0", size=12),
        )],
        sliders=[dict(
            active=4,
            currentvalue={"prefix": "Redshifted Lens Mass: ", "font": {"size": 13}},
            pad={"t": 45},
            steps=build_slider_steps(1),
        )],
    )

    fig.update_xaxes(title_text="Frequency f [Hz]", gridcolor="#334155", row=1, col=1)
    fig.update_yaxes(title_text="|F(f)|", range=[0.0, 3.2], gridcolor="#334155", row=1, col=1)
    fig.update_xaxes(title_text="Frequency f [Hz]", gridcolor="#334155", row=1, col=2)
    fig.update_yaxes(title_text="Characteristic Strain 2f |h̃(f)|", gridcolor="#334155", row=1, col=2)

    out_path = "docs/microlensing_explorer.html"
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
    print(f"Saved interactive demo to {out_path}")


if __name__ == "__main__":
    build_explorer()