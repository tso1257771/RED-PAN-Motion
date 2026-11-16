#!/usr/bin/env python
"""Polarity read at a picker's own P pick: the dense model's polarity head against two-stage use
of the first-motion classifiers (Ross et al., DiTingMotion) on the same picks.

The picks are those of ``--dense`` at ``--position``: the highest P candidate within 0.5 s of the
catalog P with probability >= ``--p-threshold`` (``score.best_label_matched_peak``). The classifier
caches come from ``run_short.py --p-from-cache <the same dense cache>``, which placed each window
on that pick (records without a pick were read at the catalog P and are counted as failures here).
For each source, at each polarity threshold of ``--polarity-grid``:

  coverage             records with a pick and max(up, down) >= threshold, over all records
  accuracy             correct up/down among those records
  correct_record_rate  coverage x accuracy
  accuracy_picked      correct up/down among all records with a pick (no confidence threshold)

Writes ``at_pick_metrics.csv`` (the fixed ``--polarity-threshold``) and ``at_pick_sweep.csv`` to
``--out-dir``. ``--query`` and ``--exclude`` restrict the records as in score.py.

    python score_at_pick.py --dense outputs/edge_rp90.h5 \\
        --short outputs/ross_at_edge_pick.h5 outputs/ditingmotion_at_edge_pick.h5 --out-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import score  # noqa: E402


def dense_source(path: Path, position: int, p_thr: float, rows) -> dict:
    """Polarity head of a dense model at its own pick (one row per record, by source row)."""
    data = score.load_dense(path, rows)
    take = data["position_index"] == position
    pol = data["p_best_polarity"][take]
    return dict(
        name=score.DISPLAY[data["model"]],
        source_row=data["source_row"][take],
        label=data["label"][take],
        picked=data["p_best"][take] >= p_thr,
        up=np.nan_to_num(pol[:, 1]),
        down=np.nan_to_num(pol[:, 2]),
    )


def short_source(path: Path, rows) -> dict:
    """A classifier read at the picks (centre position of its window)."""
    with h5py.File(path, "r") as h5:
        if "has_pick" not in h5:
            raise SystemExit(f"{path}: not a run_short.py --p-from-cache output")
        model = str(h5.attrs["model"])
        d = dict(
            name=score.DISPLAY[model] + " at pick",
            source_row=h5["source_row"][:].astype(int),
            label=h5["label"][:].astype("U1"),
            picked=h5["has_pick"][:].astype(bool),
            up=h5["scores"][:, 1, 0],
            down=h5["scores"][:, 1, 1],
            p_source=str(h5.attrs["p_source"]),
        )
    if rows is not None:
        keep = np.isin(d["source_row"], list(rows))
        d = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return d


def metrics(src: dict, thr: float) -> dict:
    correct = (src["up"] >= src["down"]) == (src["label"] == "U")
    accepted = src["picked"] & (np.maximum(src["up"], src["down"]) >= thr)
    return dict(
        source=src["name"],
        polarity_threshold=float(thr),
        n=len(correct),
        n_picked=int(src["picked"].sum()),
        accuracy_picked=float(correct[src["picked"]].mean()) if src["picked"].any() else np.nan,
        coverage=float(accepted.mean()),
        accuracy=float(correct[accepted].mean()) if accepted.any() else np.nan,
        correct_record_rate=float((accepted & correct).mean()),
        n_accepted=int(accepted.sum()),
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dense", type=Path, required=True, help="dense-model cache (run_dense.py)")
    p.add_argument(
        "--short", type=Path, nargs="+", required=True, help="run_short.py --p-from-cache"
    )
    p.add_argument("--position", type=int, default=1)
    p.add_argument("--p-threshold", type=float, default=0.3)
    p.add_argument("--polarity-threshold", type=float, default=0.5)
    p.add_argument("--polarity-grid", default="0.05:0.95:0.05")
    p.add_argument("--records", type=Path, default=HERE / "data" / "ceed_polarity_ud_38447.csv")
    p.add_argument("--query", default=None, help="pandas query on the record list (score.py)")
    p.add_argument(
        "--exclude",
        nargs="+",
        type=Path,
        default=None,
        metavar="LIST",
        help="exclusion lists (score.py --exclude): score only the records not listed",
    )
    p.add_argument(
        "--via-ceed-sc-mosaic",
        choices=["drop", "keep"],
        default="drop",
        help="records flagged via_ceed_sc_mosaic_only in the lists: drop them (default) or keep them",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    rows = score.keep_rows(args.records, args.query, args.exclude, args.via_ceed_sc_mosaic)
    dense = dense_source(args.dense, args.position, args.p_threshold, rows)
    sources = [dense]
    for path in args.short:
        s = short_source(path, rows)
        if Path(s.pop("p_source")).name != args.dense.name:
            raise SystemExit(f"{path}: its picks do not come from {args.dense.name}")
        order = pd.Series(np.arange(len(s["source_row"])), index=s["source_row"])
        idx = order.loc[dense["source_row"]].to_numpy()  # align to the dense records
        s = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        if not np.array_equal(s["picked"], dense["picked"]):
            raise SystemExit(f"{path}: its picks differ from those of {args.dense.name}")
        sources.append(s)
    grid = score.parse_grid(args.polarity_grid)
    if not np.any(np.isclose(grid, args.polarity_threshold)):
        grid = np.sort(np.append(grid, args.polarity_threshold))
    sweep = [metrics(s, t) for s in sources for t in grid]
    fixed = [m for m in sweep if np.isclose(m["polarity_threshold"], args.polarity_threshold)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fixed).to_csv(
        args.out_dir / "at_pick_metrics.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(sweep).to_csv(args.out_dir / "at_pick_sweep.csv", index=False, float_format="%.8g")
    manifest = dict(
        dense={"path": str(args.dense.resolve()), "sha256": common.sha256_file(args.dense)},
        short={str(s): common.sha256_file(s) for s in args.short},
        position=args.position, p_threshold=args.p_threshold,
        polarity_threshold=args.polarity_threshold, query=args.query,
        exclude=[str(f) for f in score.exclusion_files(args.exclude)] if args.exclude else None,
        via_ceed_sc_mosaic=args.via_ceed_sc_mosaic if args.exclude else None,
        n_records=len(rows) if rows is not None else None,
    )  # fmt: skip
    with open(args.out_dir / "at_pick_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(pd.DataFrame(fixed).to_string(index=False))


if __name__ == "__main__":
    main()
