#!/usr/bin/env python
"""Table III: recall of the first-motion polarity by position of the catalog P, and precision, recall
and F1 at the P pick, from the files of ``run_moved.py``.

A record has a polarity when the larger of the up and down outputs reaches ``--polarity-threshold``.
For a model with a picker, its own P pick must also reach ``--p-threshold``, and the polarity is the
one at that pick. Ross et al. and DiTingMotion have no picker, so only their polarity counts.

  recall     records with the correct polarity over all records
  precision  records with the correct polarity over the records with a polarity

The last three columns are read at the P pick in the window that is not moved. The classifiers take
the picks of a model with a picker there (``--at-pick``, the files of ``run_short.py --p-from-cache``,
in which a record without a pick counts as a record without a polarity).

    python score_moved.py --runs outputs/*_moved.npz --out results/table3.csv \\
        --at-pick outputs/ross_at_edge_pick.h5 outputs/ditingmotion_at_edge_pick.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score


def counts(up, down, label, picked, threshold) -> tuple[int, int, int]:
    """(records with the correct polarity, records with a polarity, all records)."""
    up, down = np.nan_to_num(up), np.nan_to_num(down)
    given = picked & (np.maximum(up, down) >= threshold)
    correct = given & ((up >= down) == (label == "U"))
    return int(correct.sum()), int(given.sum()), len(label)


def precision_recall_f1(correct: int, given: int, total: int) -> tuple[float, float, float]:
    return (score.safe_div(correct, given), score.safe_div(correct, total),
            score.safe_div(2 * correct, given + total))  # fmt: skip


def load_run(path: Path, rows) -> dict:
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    if rows is not None:
        keep = np.isin(d["source_row"], list(rows))
        for k in ("source_row", "label", "up", "down", "p_score", "p_offset"):
            if k in d:
                d[k] = d[k][keep]
    return d


def load_at_pick(path: Path, rows) -> dict:
    with h5py.File(path, "r") as h5:
        if "has_pick" not in h5:
            raise SystemExit(f"{path}: not a run_short.py --p-from-cache output")
        d = dict(model=str(h5.attrs["model"]), source_row=h5["source_row"][:],
                 label=h5["label"][:].astype("U1"), picked=h5["has_pick"][:].astype(bool),
                 up=h5["scores"][:, 1, 0], down=h5["scores"][:, 1, 1])  # fmt: skip
    if rows is not None:
        keep = np.isin(d["source_row"], list(rows))
        d = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return d


def table(runs: list[dict], at_pick: dict, p_threshold: float, threshold: float) -> pd.DataFrame:
    out = []
    for d in runs:
        model, has_picker = str(d["model"]), "p_score" in d
        picked = d["p_score"] >= p_threshold if has_picker else np.ones(d["up"].shape, bool)
        row = dict(model=score.DISPLAY[model], n=len(d["label"]))
        for j, x in enumerate(d["position_s"]):
            c = counts(d["up"][:, j], d["down"][:, j], d["label"], picked[:, j], threshold)
            row[f"recall_{x:+.1f}s"] = precision_recall_f1(*c)[1]
            if has_picker and x == 0:
                row.update(zip(("precision", "recall", "F1"), precision_recall_f1(*c)))
        if not has_picker and model in at_pick:
            a = at_pick[model]
            if not np.array_equal(np.sort(a["source_row"]), np.sort(d["source_row"])):
                raise SystemExit(f"{model}: the records at the pick are not those of the run")
            c = counts(a["up"], a["down"], a["label"], a["picked"], threshold)
            row.update(zip(("precision", "recall", "F1"), precision_recall_f1(*c)))
        out.append(row)
    t = pd.DataFrame(out)
    last = [c for c in ("precision", "recall", "F1") if c in t]
    return t[[c for c in t if c not in last] + last]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="files of run_moved.py")
    p.add_argument(
        "--at-pick", type=Path, nargs="*", default=[], help="run_short.py --p-from-cache"
    )
    p.add_argument("--p-threshold", type=float, default=0.3)
    p.add_argument("--polarity-threshold", type=float, default=0.3)
    p.add_argument("--records", type=Path, default=HERE / "data" / "ceed_polarity_ud_38447.csv")
    p.add_argument("--query", default=None, help="pandas query on the record list (score.py)")
    p.add_argument("--exclude", nargs="+", type=Path, default=None, metavar="LIST",
                   help="exclusion lists (score.py --exclude)")  # fmt: skip
    p.add_argument("--via-ceed-sc-mosaic", choices=["drop", "keep"], default="drop",
                   help="records flagged via_ceed_sc_mosaic_only in the lists (score.py)")  # fmt: skip
    p.add_argument("--out", type=Path, default=None, help="also write the table as CSV")
    args = p.parse_args()
    rows = score.keep_rows(args.records, args.query, args.exclude, args.via_ceed_sc_mosaic)
    runs = [load_run(f, rows) for f in args.runs]
    for d in runs[1:]:
        if not np.array_equal(d["source_row"], runs[0]["source_row"]):
            raise SystemExit(f"{d['model']}: its records are not those of {runs[0]['model']}")
    at_pick = {d["model"]: d for d in (load_at_pick(f, rows) for f in args.at_pick)}
    t = table(runs, at_pick, args.p_threshold, args.polarity_threshold)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(args.out, index=False, float_format="%.8g")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
