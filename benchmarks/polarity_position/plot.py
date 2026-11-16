#!/usr/bin/env python
"""Plot the polarity-position benchmark from the audited fixed metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))  # benchmarks/: rpm_bench
from rpm_bench import extra

COLORS = {
    "edge_rp90": "#0072B2",
    "redpan_motion": "#D55E00",
    "ross": "#666666",
    "ditingmotion": "#CC79A7",
}
LABELS = {
    "edge_rp90": "Edge-RPM",
    "redpan_motion": "RP-Motion",
    "ross": "Ross et al.",
    "ditingmotion": "DiTingMotion",
}
MARKERS = {
    "edge_rp90": "o",
    "redpan_motion": "s",
    "ross": "^",
    "ditingmotion": "v",
}
# dense models run by programs outside this repository (rpm_bench.extra)
EXTRA_DENSE = tuple(extra.dense_polarity())
LABELS.update(extra.labels())
for _name, (_color, _marker) in extra.get("POLARITY_STYLES", {}).items():
    COLORS[_name], MARKERS[_name] = _color, _marker
DENSE_MODELS = ("edge_rp90", "redpan_motion", *EXTRA_DENSE)
ALL_MODELS = ("edge_rp90", "redpan_motion", "ross", "ditingmotion", *EXTRA_DENSE)


def values(frame: pd.DataFrame, model: str, column: str) -> np.ndarray:
    rows = frame.loc[frame.model == model].sort_values("position_index")
    if len(rows) != 3:
        raise ValueError(f"expected three rows for {model}, found {len(rows)}")
    return rows[column].to_numpy(dtype=float)


def style_axis(axis: plt.Axes, y_ticks: list[float]) -> None:
    axis.set_xlim(-0.12, 2.12)
    axis.set_xticks((0, 1, 2), ("P1", "P2", "P3"))
    axis.set_yticks(y_ticks)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(0.65)
    axis.spines["bottom"].set_linewidth(0.65)
    axis.tick_params(width=0.6, length=2.5, pad=1.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "fixed_metrics.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "fig4_polarity_position.pdf",
    )
    args = parser.parse_args()
    frame = pd.read_csv(args.metrics)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.6,
            "legend.fontsize": 6.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 1.82), constrained_layout=False)
    figure.subplots_adjust(left=0.062, right=0.995, bottom=0.18, top=0.74, wspace=0.31)
    x = np.arange(3)

    line_handles = []
    for model in ALL_MODELS:
        handle = axes[0].plot(
            x,
            values(frame, model, "catalog_accuracy_all"),
            color=COLORS[model],
            marker=MARKERS[model],
            markersize=4.0,
            markeredgewidth=0.65,
            linewidth=1.25,
            label=LABELS[model],
            zorder=3,
        )[0]
        line_handles.append(handle)
    axes[0].set_ylim(0.2, 0.98)
    axes[0].set_ylabel("Polarity accuracy")
    axes[0].set_title("(a) Catalog P", loc="left", fontweight="bold", pad=3)
    style_axis(axes[0], [0.2, 0.4, 0.6, 0.8, 1.0])

    for model in DENSE_MODELS:
        color = COLORS[model]
        axes[1].plot(
            x,
            values(frame, model, "p_recall"),
            color=color,
            marker=MARKERS[model],
            markersize=3.8,
            linewidth=1.25,
            zorder=3,
        )
        axes[1].plot(
            x,
            values(frame, model, "s_recall"),
            color=color,
            marker=MARKERS[model],
            markerfacecolor="white",
            markersize=3.8,
            markeredgewidth=0.8,
            linewidth=1.05,
            linestyle="--",
            zorder=3,
        )
    axes[1].set_ylim(0.92, 1.002)
    axes[1].set_ylabel("Matched recall")
    axes[1].set_title("(b) Phase picks", loc="left", fontweight="bold", pad=3)
    style_axis(axes[1], [0.92, 0.94, 0.96, 0.98, 1.00])
    p_key = mpl.lines.Line2D([], [], color="#333333", marker="o", linewidth=1.1, label="P")
    s_key = mpl.lines.Line2D(
        [],
        [],
        color="#333333",
        marker="o",
        markerfacecolor="white",
        linestyle="--",
        linewidth=1.0,
        label="S",
    )
    axes[1].legend(
        handles=(p_key, s_key),
        loc="lower left",
        ncol=2,
        frameon=False,
        handlelength=1.7,
        columnspacing=0.9,
        borderaxespad=0.25,
    )

    for model in DENSE_MODELS:
        axes[2].plot(
            x,
            values(frame, model, "model_p_correct_record_rate"),
            color=COLORS[model],
            marker=MARKERS[model],
            markersize=4.0,
            markeredgewidth=0.65,
            linewidth=1.25,
            zorder=3,
        )
    axes[2].set_ylim(0.70, 0.86)
    axes[2].set_ylabel("Correct records / all records")
    axes[2].set_title("(c) Picked P and polarity", loc="left", fontweight="bold", pad=3)
    style_axis(axes[2], [0.70, 0.74, 0.78, 0.82, 0.86])

    figure.legend(
        handles=line_handles,
        labels=[LABELS[model] for model in ALL_MODELS],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.15,
        handletextpad=0.4,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight", pad_inches=0.015)
    figure.savefig(args.out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(figure)


if __name__ == "__main__":
    main()
