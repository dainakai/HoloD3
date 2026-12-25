"""Render a static overview for Markdown readers from the published measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .report import WEB


def overview(web, font=None):
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    if font:
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 15,
            "axes.labelsize": 17,
            "axes.linewidth": 1.35,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.major.width": 1.25,
            "ytick.major.width": 1.25,
            "axes.grid": False,
            "svg.hashsalt": "holod3-particles",
            "svg.fonttype": "path",
        }
    )
    payload = json.loads((web / "measurements.js").read_text().removeprefix("const BENCH = ").strip().removesuffix(";"))
    c = payload["cases"]["reference"]
    gates = payload["gates"]
    n = sum(map(len, c["truth"]))
    styles = [
        ("022", "v0.2.2 YOLO", "#2156a3", "--", "s"),
        ("center-phase", "v0.3.0 Center + phase", "#00725a", "-", "o"),
        ("rihvr", "RIHVR (oracle)", "#bf490b", "-.", "^"),
    ]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    for m, label, color, ls, marker in styles:
        pred = c["rows"][m]["frames"]
        f1 = []
        for i, gate in enumerate(gates):
            delta = []
            for t, p in zip(c["truth"], pred, strict=True):
                for row in p:
                    j = row[5][i] if isinstance(row[5], list) else row[5]
                    if j >= 0:
                        delta.append(np.subtract(row[2:4], t[j][2:4]))
            f1.append(2 * len(delta) / (n + sum(map(len, pred))))
            if gate == 4:
                for k, left, right in ((0, 1, 1e5), (1, 0.01, 1e3)):
                    values = np.sort(np.abs(np.asarray(delta)[:, k]))
                    x = np.r_[left, values[(values > left) & (values < right)], right]
                    y = 100 * np.searchsorted(values, x, side="right") / n
                    ax[k + 1].step(x, y, where="post", color=color, ls=ls, lw=2.3)
        ax[0].plot(gates, f1, label=label, ls=ls, lw=2.3, marker=marker, ms=8, mfc="white", mew=1.8, color=color)
    ax[0].set(xscale="log", xlim=(0.45, 9), ylim=(0, 1.04), xlabel="XY gate [px]", ylabel="F1")
    ax[0].set_xticks(gates, [str(g) for g in gates])
    ax[0].minorticks_off()
    for a, label, lower in zip(ax[1:], ["Depth tolerance [µm]", "Diameter tolerance [µm]"], [0, -2], strict=True):
        a.set(
            xscale="log",
            xlabel=label,
            ylabel="All targets within limit [%]",
            ylim=(0, 104),
            xlim=(10.0**lower, 10.0 ** (lower + 5)),
        )
        a.set_xticks(10.0 ** np.arange(lower, lower + 6))
    fig.legend(loc="outside lower center", frameon=False, ncol=3, handlelength=3.2)
    fig.savefig(web / "reference.svg", metadata={"Date": None})
    plt.close(fig)
    svg = web / "reference.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--web", type=Path, default=WEB)
    p.add_argument("--font", type=Path)
    args = p.parse_args()
    overview(args.web, args.font)
