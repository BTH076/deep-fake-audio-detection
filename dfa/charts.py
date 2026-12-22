"""Plotly views of the waveform, STFT, and model outputs."""

import numpy as np
import plotly.graph_objects as go
from scipy.signal import get_window

from .assets import AASIST, HYBRID, WAV2VEC
from .audio import SAMPLE_RATE, Window

INK = "#dbe7f4"
MUTED = "#9cb2c9"
GRID = "#26364a"
TEAL = "#56e3cb"
BLUE = "#81aaff"
LILAC = "#c4a7ff"
MODEL_COLORS = {AASIST: BLUE, WAV2VEC: LILAC, HYBRID: TEAL}
COLORSCALE = [
    (0.00, "#101927"),
    (0.30, "#24375b"),
    (0.55, "#386b9a"),
    (0.80, "#35b7ac"),
    (1.00, "#c4f9c8"),
]


def _style(fig: go.Figure, *, height: int, x: str = "", y: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=16, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,17,28,0.56)",
        font=dict(color=INK, family="Inter, system-ui, sans-serif", size=12),
        hoverlabel=dict(bgcolor="#17263a", bordercolor=GRID, font_color=INK),
        legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom"),
    )
    fig.update_xaxes(title=x, gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(title=y, gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    return fig


def _mark_windows(fig: go.Figure, windows: tuple[Window, ...]) -> None:
    for window in windows:
        left, right = window.span
        fig.add_vrect(
            x0=left,
            x1=right,
            fillcolor=TEAL,
            opacity=0.10,
            line_width=1,
            layer="above",
        )


def waveform(signal: np.ndarray, windows: tuple[Window, ...]) -> go.Figure:
    if len(signal) <= 4800:
        time = np.arange(len(signal)) / SAMPLE_RATE
        amplitude = signal
    else:
        # One min/max pair per block preserves brief peaks at any displayed duration.
        stride = int(np.ceil(len(signal) / 2400))
        starts = np.arange(0, len(signal), stride)
        time = np.repeat(starts / SAMPLE_RATE, 2)
        amplitude = np.column_stack(
            [np.minimum.reduceat(signal, starts), np.maximum.reduceat(signal, starts)]
        ).ravel()
    fig = go.Figure(
        go.Scatter(
            x=time,
            y=amplitude,
            mode="lines",
            line=dict(color=TEAL, width=1),
            hovertemplate="%{x:.3f} s · %{y:.3f}<extra></extra>",
        )
    )
    _mark_windows(fig, windows)
    return _style(fig, height=282, x="Temps (s)", y="Amplitude")


def spectrogram(signal: np.ndarray, windows: tuple[Window, ...]) -> go.Figure:
    size = 512
    hop = max(128, int(np.ceil(len(signal) / 700)))
    centers = np.arange(0, len(signal), hop)
    padded = np.pad(signal, (size // 2, size // 2))
    frames = padded[centers[:, None] + np.arange(size)]
    spectrum = np.fft.rfft(frames * get_window("hann", size), axis=-1)
    magnitude = np.maximum(np.abs(spectrum.T), 1e-9)
    db = np.clip(20 * np.log10(magnitude / magnitude.max()), -85, 0)
    if np.max(np.abs(signal)) <= 1e-6:
        db.fill(-85)
    fig = go.Figure(
        go.Heatmap(
            x=centers / SAMPLE_RATE,
            y=np.fft.rfftfreq(size, 1 / SAMPLE_RATE) / 1000,
            z=db.astype(np.float32),
            zmin=-85,
            zmax=0,
            colorscale=COLORSCALE,
            colorbar=dict(title="dB rel.", thickness=8),
            hovertemplate="%{x:.2f} s · %{y:.2f} kHz · %{z:.1f} dB<extra></extra>",
        )
    )
    _mark_windows(fig, windows)
    return _style(fig, height=282, x="Temps (s)", y="Fréquence (kHz)")


def prediction_chart(predictions: list[tuple[str, float, str]]) -> go.Figure:
    names, scores, labels = zip(*predictions)
    fig = go.Figure(
        go.Bar(
            x=[100 * score for score in scores],
            y=names,
            orientation="h",
            marker_color=[MODEL_COLORS[name] for name in names],
            text=labels,
            customdata=labels,
            hovertemplate="%{y} · %{x:.2f} % · %{customdata}<extra></extra>",
        )
    )
    fig.add_vline(x=50, line_color=MUTED, line_dash="dot")
    fig.update_xaxes(range=[0, 100], ticksuffix=" %")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, height=125 + 48 * len(names), x="Score Fake")


def robustness_chart(
    conditions: list[str], scores: dict[str, list[float]]
) -> go.Figure:
    fig = go.Figure()
    for model, values in scores.items():
        fig.add_trace(
            go.Scatter(
                x=conditions,
                y=[100 * score for score in values],
                name=model,
                mode="lines+markers",
                line=dict(color=MODEL_COLORS[model], width=3),
                marker=dict(size=9),
                hovertemplate="%{y:.2f} %<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_hline(y=50, line_color=MUTED, line_dash="dot")
    fig.update_yaxes(range=[-3, 103], ticksuffix=" %")
    return _style(fig, height=340, y="Score Fake")


def benchmark_chart(internal: tuple, external: tuple) -> go.Figure:
    fig = go.Figure()
    for label, rows, color in (
        ("1DFA · test interne", internal[-3:], TEAL),
        ("In-The-Wild · test externe", external, BLUE),
    ):
        fig.add_trace(
            go.Bar(
                name=label,
                x=[r[0] for r in rows],
                y=[r[1] for r in rows],
                marker_color=color,
                text=[f"{r[1]:.1f} %" for r in rows],
                textposition="outside",
                hovertemplate="%{y:.1f} %<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 109], ticksuffix=" %")
    return _style(fig, height=355, y="Accuracy par enregistrement")
