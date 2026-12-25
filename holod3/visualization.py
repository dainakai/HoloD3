"""Interactive, animated 3D particle scatter plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ESTIMATES = ("auto", "base", "rim", "frame")


def _column(frame: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"Particle CSV needs a {label} column; tried {', '.join(candidates)}")


def _measurement_columns(header: pd.DataFrame, estimates: str) -> tuple[str, str, str]:
    """Keep depth and diameter from the same estimator."""
    if estimates not in ESTIMATES:
        raise ValueError(f"Unknown estimates {estimates!r}. Choose one of {', '.join(ESTIMATES)}.")
    if estimates == "auto":
        complete = [
            kind for kind in ("rim", "frame")
            if f"{kind}_diameter_um" in header and (f"{kind}_depth_um" in header or f"{kind}_z_um" in header)
        ]
        estimates = complete[0] if len(complete) == 1 else "base"
    if estimates == "base":
        depths = ("depth_um", "z_um")
        diameters = ("final_diameter_um", "slice_diam_pred_um", "diameter_um")
    else:
        depths = (f"{estimates}_depth_um", f"{estimates}_z_um")
        diameters = (f"{estimates}_diameter_um",)
    return estimates, _column(header, depths, "z coordinate"), _column(header, diameters, "diameter")


def write_particle_animation(
    particles_csv: str | Path,
    output_html: str | Path,
    *,
    title: str = "HoloD3 particle measurements",
    embed_plotly: bool = True,
    estimates: str = "auto",
) -> Path:
    """Draw one estimate pair. Auto selects a unique correction, otherwise the base pair."""

    import plotly.graph_objects as go

    source = Path(particles_csv).expanduser().resolve()
    destination = Path(output_html).expanduser().resolve()
    header = pd.read_csv(source, nrows=0)
    x_col = _column(header, ("x_um", "seg_xc", "xc"), "x coordinate")
    y_col = _column(header, ("y_um", "seg_yc", "yc"), "y coordinate")
    estimates, z_col, diameter_col = _measurement_columns(header, estimates)
    columns = [x_col, y_col, z_col, diameter_col]
    if "frame" in header:
        columns.append("frame")
    frame = pd.read_csv(source, usecols=columns)
    if frame.empty:
        raise ValueError(f"Particle CSV is empty: {source}")
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    finite = np.isfinite(frame.to_numpy(dtype=float)).all(axis=1)
    if not finite.all():
        if estimates != "base":
            raise ValueError(f"Non-finite coordinates, frame or diameter for {estimates} estimates.")
        frame = frame.loc[finite].copy()
    if frame.empty:
        raise ValueError("Particle CSV has no rows with finite coordinates, frame, and diameter.")
    if "frame" not in frame:
        frame["frame"] = 0

    diameter = frame[diameter_col].to_numpy(float)
    low, high = float(np.percentile(diameter, 5)), float(np.percentile(diameter, 95))
    span = max(high - low, 1e-6)
    color_min, color_max = float(diameter.min()), float(diameter.max())

    def trace(value: int | float, subset: pd.DataFrame) -> go.Scatter3d:
        diameters = subset[diameter_col].to_numpy(float)
        return go.Scatter3d(
            x=subset[x_col],
            y=subset[y_col],
            z=subset[z_col],
            mode="markers",
            marker={
                "size": 4.0 + 10.0 * np.clip((diameters - low) / span, 0.0, 1.0),
                "color": subset[diameter_col],
                "colorscale": "Viridis",
                "cmin": color_min,
                "cmax": color_max,
                "colorbar": {"title": "Diameter (µm)"},
                "opacity": 0.75,
            },
            customdata=diameters,
            hovertemplate=(
                f"frame={value}<br>{x_col}=%{{x}}<br>{y_col}=%{{y}}<br>{z_col}=%{{z}}"
                f"<br>{diameter_col}=%{{customdata:.2f}} µm<extra></extra>"
            ),
        )

    animation_frames = [
        go.Frame(data=[trace(value, group)], name=str(value)) for value, group in frame.groupby("frame", sort=True)
    ]
    steps = [
        {
            "args": [[item.name], {"frame": {"duration": 250, "redraw": True}, "mode": "immediate"}],
            "label": item.name,
            "method": "animate",
        }
        for item in animation_frames
    ]
    figure = go.Figure(data=animation_frames[0].data, frames=animation_frames)
    figure.update_layout(
        title=title,
        meta={"estimates": estimates, "depth_column": z_col, "diameter_column": diameter_col},
        template="plotly_white",
        scene={
            "xaxis_title": f"{x_col} (µm)" if x_col.endswith("_um") else x_col,
            "yaxis_title": f"{y_col} (µm)" if y_col.endswith("_um") else y_col,
            "zaxis_title": f"{z_col} (µm)" if z_col.endswith("_um") else z_col,
            "aspectmode": "data",
        },
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.0,
                "y": 0.0,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 250, "redraw": True}, "fromcurrent": True}],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[{"active": 0, "currentvalue": {"prefix": "Frame "}, "steps": steps}],
        annotations=[
            {
                "text": f"Independent per-frame measurements · {z_col} · {diameter_col}",
                "xref": "paper",
                "yref": "paper",
                "x": 1.0,
                "y": 0.0,
                "showarrow": False,
                "xanchor": "right",
            }
        ],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        destination,
        include_plotlyjs=True if embed_plotly else "cdn",
        full_html=True,
        auto_play=False,
    )
    return destination
