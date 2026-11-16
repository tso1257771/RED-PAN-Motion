#!/usr/bin/env python
"""Fig. 3: plot joint recall (or F1) against S-P time from ``f1_vs_sp_time.csv`` (score_fig3.py).

One axis: the score of each model in each S-P bin at the fixed threshold of Table III, with the
bootstrap 95% interval as an error bar when the CSV has it (``--metric recall``: recall_lo/hi;
``F1``: F1_lo/hi). The number of earthquake records in each bin is printed under its tick label.
``--metric F1_fit`` plots the first submission's curve (thresholds fitted in each bin, no interval).
The bins are read from the CSV. Writes ``--out`` as .pdf and .png at IEEE column width; needs
matplotlib.

Example:
    python plot_fig3.py --csv results/f1_vs_sp_time.csv --out results/fig3_f1_sp
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rpm_bench import config, extra

# keys of score_fig3.py -> the names of Table III
DISPLAY = {
    "edge": "Edge-RPM",
    "rpm": "RP-Motion",
    "redpan": "RED-PAN",
    "redpan_240107": "RED-PAN",
    "eqt_stead": "EQT-S",
    "eqt_instance": "EQT-I",
    "phasenet_stead": "PhaseNet-S",
    "phasenet_instance": "PhaseNet-I",
    **extra.labels(),
}
# fixed categorical order (validated: dataviz validate_palette.js, light surface #ffffff)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v", "X"]
YLABEL = {
    "recall": "Joint recall",
    "F1": "Joint $F_1$",
    "F1_fit": "Joint $F_1$ (fitted thresholds)",
}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument(
        "--csv", type=Path, default=None, help="input (default <results_root>/f1_vs_sp_time.csv)"
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output path; .pdf and .png are written (default <results_root>/fig3_f1_sp)",
    )
    p.add_argument("--metric", choices=list(YLABEL), default="recall")
    p.add_argument(
        "--models",
        nargs="+",
        default=extra.get("FIG3_ORDER", ["edge", "rpm", "redpan", "eqt_stead", "eqt_instance"]),
        help="model keys, in legend and color order (at most 6)",
    )
    args = p.parse_args()
    if len(args.models) > len(COLORS):
        p.error(f"at most {len(COLORS)} models")
    cfg = config.load(args.config)
    csv = args.csv or cfg["results_root"] / "f1_vs_sp_time.csv"
    out = args.out or cfg["results_root"] / "fig3_f1_sp"
    out.parent.mkdir(parents=True, exist_ok=True)

    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tab = pd.read_csv(csv)
    tab = tab[tab.bin != "noise"]
    missing = [m for m in args.models if m not in set(tab.key)]
    if missing:
        raise SystemExit(f"{csv}: no rows for {missing}")
    bins = list(dict.fromkeys(tab[tab.key == args.models[0]].bin))
    counts = tab[tab.key == args.models[0]].set_index("bin").n.reindex(bins).fillna(0).astype(int)
    lo_col, hi_col = {"recall": ("recall_lo", "recall_hi"), "F1": ("F1_lo", "F1_hi")}.get(
        args.metric, (None, None)
    )

    # fonttype 42 embeds TrueType fonts (IEEE graphics); drawn at column width (3.5 in)
    plt.rcParams.update(
        {"font.size": 7.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42}
    )
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(bins))
    width = 0.5  # spread of the markers of one bin
    off = np.linspace(-width / 2, width / 2, len(args.models))
    for i, m in enumerate(args.models):
        sub = tab[tab.key == m].set_index("bin").reindex(bins)
        y = sub[args.metric].to_numpy(float)
        yerr = None
        if lo_col in sub and sub[lo_col].notna().any():
            yerr = np.vstack([y - sub[lo_col].to_numpy(float), sub[hi_col].to_numpy(float) - y])
        ax.errorbar(x + off[i], y, yerr=yerr, color=COLORS[i], marker=MARKERS[i], ms=3.2, lw=1.0,
                    elinewidth=0.8, capsize=1.2, label=DISPLAY.get(m, m), zorder=3)  # fmt: skip
    ax.set_xticks(x)
    # record counts in thousands, so that the labels of nine bins fit at column width
    ax.set_xticklabels([f"{b}\n{n / 1000:.1f}" for b, n in counts.items()], fontsize=6)
    ax.set_xlabel("S-P time (s) and earthquake records per bin (thousands)", fontsize=7)
    ax.set_ylabel(YLABEL[args.metric], fontsize=7.5)
    ax.set_ylim(0, 1.02)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", color="#e6e6e3", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=6.5,
                    frameon=False, handlelength=1.6, columnspacing=1.2)  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight",
                    bbox_extra_artists=(leg,), pad_inches=0.03)  # fmt: skip
    print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
