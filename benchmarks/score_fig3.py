#!/usr/bin/env python
"""Fig. 3: joint detection and picking against catalog S-P time (``f1_vs_sp_time.csv``).

Earthquakes: the six shared datasets (STEAD: the 16,301 test.npy earthquakes not in the 90 s
training/validation split). Noise: the pooled test noise of five sets (STEAD, INSTANCE and TW noise
records of the runs, plus the GeoNet and RockNet test noise; 92,213 records). ``--rose-noise test``
(native protocol) adds a sixth set, the RoSE test noise windows (``rose_noise_test.csv``, the middle
60 s of each window).

``--protocol native`` (default): every model's rows come from the sliding-window runs over whole
records (``run_native.py``, or another runner for the models of ``rpm_bench.extra``), and the
records are those common to all scored models. ``--protocol static``: the RED-PAN models' single label-placed windows and their pooled-noise
runs (``run_static.py``, ``run_noise.py``), each model on its own records, as in the first
submission.

For each model and S-P bin (``--edges``, seconds; default 0, 5, ..., 30, 45, 60, inf):
  n, n_<dataset>        earthquake records in the bin, in total and by dataset
  recall, F1            at the fixed threshold of Table II (detection, P and S >= 0.3), with the
                        pooled-noise false positives of the model charged to every bin for F1
  recall_lo, recall_hi, F1_lo, F1_hi
                        bootstrap 95% intervals (earthquakes resampled by event, the pooled noise by
                        record, the same noise draws for every bin and model; rpm_bench/stats.py and
                        build_event_maps.py)
  mask, P, S, recall_fit, F1_fit
                        the thresholds with the best F1 in the bin over mask 0.1-0.7, P 0.1-0.5,
                        S 0.1-0.5, and the recall and F1 there (the first submission's curve; the
                        thresholds are chosen on the test records)
One more row per model, bin ``noise``, gives the pooled-noise false positives at the fixed
threshold (``fp``), the hours of noise (``noise_hours``) and false positives per hour (``fp_per_hour``).
Plotted by plot_fig3.py. A bin without earthquakes gets n = 0 and empty scores (with a warning).

``--exclude`` drops the records of exclusion lists (rpm_bench.results.read_exclusions, as in
score_table3.py) from every model before the common-record intersection: the listed earthquakes
under both protocols, the listed noise records under the native protocol (the static pooled-noise
rows have no record names); the counts removed are logged. ``--rose-labels manual`` keeps, of the
RoSE records, only those whose P and S labels are both analyst picks
(rpm_bench.results.rose_manual_evids), as ``score_table3.py --rose-labels manual`` does; the
default scores all of them.
"""

from __future__ import annotations

import argparse
import logging
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from rpm_bench import config, extra, stats
from rpm_bench.constants import COMMON_THR, P_TOL_SEC as TOL_P, S_TOL_SEC as TOL_S
from rpm_bench.picks import within
from rpm_bench.results import (
    POOLS,
    exclusion_files,
    native_csv,
    noise_csv,
    read_exclusions,
    rose_manual_evids,
    shared_sets,
    static_csv,
    stead_heldout,
)

EDGES = [0, 5, 10, 15, 20, 25, 30, 45, 60, np.inf]
MASK_THR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
P_THR = [0.1, 0.2, 0.3, 0.4, 0.5]
S_THR = [0.1, 0.2, 0.3, 0.4, 0.5]
COLS = [
    "evid",
    "label_type",
    "ps_diff_sec",
    "mask_mean",
    "P_pick_prob",
    "S_pick_prob",
    "P_residual_sec",
    "S_residual_sec",
]
NATIVE_NOISE = ("stead", "instance", "tw", "geonet_noise_test", "rocknet_noise_test")
NOISE_SEC = {"stead": 60.0, "instance": 90.0, "tw": 90.0, "geonet_noise_test": 90.0,
             "rocknet_noise_test": 90.0, "rose_noise_test": 60.0}  # fmt: skip
REDPAN_FAMILY = ("edge", "rpm", "redpan", "redpan_240107")
LABEL = {
    "edge": "EdgeRP90",
    "rpm": "RED-PAN-Motion",
    "redpan": "RED-PAN 60s",
    "eqt_stead": "EQTransformer (STEAD)",
    "eqt_instance": "EQTransformer (INSTANCE)",
    "phasenet_stead": "PhaseNet (STEAD)",
    "phasenet_instance": "PhaseNet (INSTANCE)",
    **extra.labels(),
}


def bin_labels(edges) -> list[str]:
    """'0-5', ..., '45-60', '>60' for the bin edges."""
    lab = [f"{a:g}-{b:g}" for a, b in zip(edges[:-2], edges[1:-1])]
    return lab + [f">{edges[-2]:g}" if np.isinf(edges[-1]) else f"{edges[-2]:g}-{edges[-1]:g}"]


def per_trace(df, key="evid"):
    """The highest-mean-mask row of each ``key``."""
    return df.sort_values([key, "mask_mean"], ascending=[True, False]).drop_duplicates(
        key, keep="first"
    )


def load_eq(cfg, paths, clean) -> pd.DataFrame:
    """Best-row earthquake records of the shared sets (STEAD: held-out records only), with the
    dataset name in ``dataset`` and the event in ``event``."""
    eqs = []
    for ds, f in paths.items():
        d = per_trace(pd.read_csv(f, usecols=COLS, low_memory=False))
        d["evid"] = d.evid.astype(str)
        e = d[d.label_type == "earthquake"]
        e = e[e.evid.isin(clean)] if ds == "stead" else e
        ev = [ds + "/" + k for k in stats.events(cfg, ds, e.evid)]
        eqs.append(e.assign(dataset=ds, event=ev))
    return pd.concat(eqs, ignore_index=True)


def pooled_noise_redpan(cfg, model) -> pd.DataFrame:
    """Static protocol: best-trigger rows of the five pooled-noise sets (untriggered: mask 0)."""
    out = []
    for pool in POOLS:
        d = pd.read_csv(
            noise_csv(cfg, model, pool),
            usecols=["hdf5_index", "trigger_idx", "mask_mean", "inside_max_P", "inside_max_S"],
        )
        b = per_trace(d, "hdf5_index")
        b = b.assign(mask_mean=b.mask_mean.where(b.trigger_idx >= 0, 0.0))
        b = b.rename(columns={"inside_max_P": "P_pick_prob", "inside_max_S": "S_pick_prob"})
        sec = 60.0 if model in ("redpan", "redpan_240107") else 90.0
        out.append(b.assign(evid=pool + "_" + b.hdf5_index.astype(str), record_sec=sec))
    return pd.concat(out, ignore_index=True)


def pooled_noise_native(cfg, model, drop=None, rose_noise="none") -> pd.DataFrame:
    """Native protocol: noise rows of a model over the same five pools (and the RoSE test noise
    windows with ``rose_noise="test"``), without the records that ``drop`` ({dataset: names})
    lists."""
    out = []
    for ds in NATIVE_NOISE + (("rose_noise_test",) if rose_noise == "test" else ()):
        f = native_csv(cfg, model, ds)
        head = pd.read_csv(f, nrows=0).columns
        d = per_trace(pd.read_csv(f, usecols=COLS + (["record_sec"] if "record_sec" in head
                                                     else [])))  # fmt: skip
        d = d[d.label_type == "noise"]
        if drop:
            d = d[~d.evid.astype(str).isin(drop.get(ds, set()))]
        d = d.assign(evid=ds + "_" + d.evid.astype(str))
        if "record_sec" not in d:
            d["record_sec"] = NOISE_SEC[ds]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def hits(eq, m, p, s):
    return (
        (eq.mask_mean >= m)
        & (eq.P_pick_prob >= p)
        & (eq.S_pick_prob >= s)
        & within(eq.P_residual_sec, TOL_P)
        & within(eq.S_residual_sec, TOL_S)
    )


def fps(nz, m, p, s):
    return (nz.mask_mean >= m) & (nz.P_pick_prob >= p) & (nz.S_pick_prob >= s)


def f1(tp, n, fp):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n if n else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def sweep(label, eq, nz, labels) -> dict:
    """{bin: (mask, P, S, F1, recall)} with the best F1 in each bin over the threshold grid."""
    n_by = eq.groupby("bin", observed=False).size().reindex(labels).fillna(0).astype(int)
    best = {b: None for b in labels}
    for m, p, s in product(MASK_THR, P_THR, S_THR):
        fp = int(fps(nz, m, p, s).sum())
        tp_by = hits(eq, m, p, s).groupby(eq.bin, observed=False).sum().reindex(labels).fillna(0)
        for b in labels:
            if n_by[b] == 0:
                continue
            sc = f1(int(tp_by[b]), int(n_by[b]), fp)
            if best[b] is None or sc > best[b][3]:
                best[b] = (m, p, s, sc, int(tp_by[b]) / int(n_by[b]))
    empty = [b for b in labels if best[b] is None]
    if empty:
        logging.warning("%s: no earthquakes in S-P bin(s) %s", label, ", ".join(empty))
    return best


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument(
        "--models",
        nargs="+",
        default=["edge", "rpm", "redpan", "eqt_stead", "eqt_instance", *extra.joint_models()],
    )
    p.add_argument("--protocol", choices=["native", "static"], default="native")
    p.add_argument("--edges", type=float, nargs="+", default=EDGES, help="S-P bin edges (s)")
    p.add_argument("--n-boot", type=int, default=stats.N_BOOT, help="bootstrap draws (0 = none)")
    p.add_argument(
        "--rose-labels",
        choices=["all", "manual"],
        default="all",
        help="RoSE records scored: all (default), or only those whose P and S labels are both "
        "analyst picks (rpm_bench.results.rose_manual_evids; reads rose_root), as score_table3.py",
    )
    p.add_argument(
        "--rose-noise",
        choices=["none", "test"],
        default="none",
        help="pooled noise without (default) or with the RoSE test noise windows "
        "(native/<model>/rose_noise_test.csv, the middle 60 s of each window); native protocol only",
    )
    p.add_argument(
        "--exclude",
        nargs="+",
        type=Path,
        default=None,
        metavar="LIST",
        help="exclusion lists as in score_table3.py (CSV: evid, label_type, native_csv, ...; a "
        "directory stands for its *_test_exclude.csv): drop the listed records from every model",
    )
    p.add_argument(
        "--out", type=Path, default=None, help="default <results_root>/f1_vs_sp_time.csv"
    )
    args = p.parse_args()
    if args.rose_noise == "test" and args.protocol != "native":
        p.error("--rose-noise test needs --protocol native")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config.load(args.config)
    clean, _ = stead_heldout(cfg)
    edges = list(args.edges)
    labels = bin_labels(edges)
    data = {}
    sets = shared_sets(args.protocol)
    drop = read_exclusions(args.exclude) if args.exclude else {}
    if args.exclude:
        logging.info("exclusion lists: %s", ", ".join(map(str, exclusion_files(args.exclude))))
    listed = {ds + "/" + e for ds, names in drop.items() for e in names}
    rose_keep = rose_manual_evids(cfg) if args.rose_labels == "manual" and "rose" in sets else None
    for m in args.models:
        static = args.protocol == "static" and m in REDPAN_FAMILY
        paths = {ds: (static_csv if static else native_csv)(cfg, m, ds) for ds in sets}
        nz = (pooled_noise_redpan(cfg, m) if static
              else pooled_noise_native(cfg, m, drop, args.rose_noise))  # fmt: skip
        eq = load_eq(cfg, paths, clean)
        if args.exclude:
            keep = ~(eq.dataset + "/" + eq.evid).isin(listed)
            if m == args.models[0]:
                logging.info("excluded earthquakes: %s",
                             {ds: int((~keep & (eq.dataset == ds)).sum()) for ds in sets})  # fmt: skip
            eq = eq[keep]
        if rose_keep is not None:
            is_rose = eq.dataset == "rose"
            ok_rose = ~is_rose | eq.evid.isin(rose_keep)
            if m == args.models[0]:
                logging.info("RoSE records with analyst P and S labels: %d of %d",
                             int((is_rose & ok_rose).sum()), int(is_rose.sum()))  # fmt: skip
            eq = eq[ok_rose]
        eq = eq[eq.ps_diff_sec > 0].copy()
        data[m] = (eq, nz)
    if args.protocol == "native":  # the same records for every model
        eq_ids = set.intersection(*[set(e.dataset + "/" + e.evid) for e, _ in data.values()])
        nz_ids = set.intersection(*[set(n.evid) for _, n in data.values()])
        data = {m: (e[(e.dataset + "/" + e.evid).isin(eq_ids)].sort_values(["dataset", "evid"]),
                    n[n.evid.isin(nz_ids)].sort_values("evid")) for m, (e, n) in data.items()}  # fmt: skip
    rows = []
    for m, (eq, nz) in data.items():
        eq = eq.reset_index(drop=True)
        eq["bin"] = pd.cut(eq.ps_diff_sec, bins=edges, labels=labels, right=False)
        fp = int(fps(nz, COMMON_THR, COMMON_THR, COMMON_THR).sum())
        hours = float(nz.record_sec.sum()) / 3600
        ok = hits(eq, COMMON_THR, COMMON_THR, COMMON_THR)
        best = sweep(LABEL.get(m, m), eq, nz, labels)
        if args.n_boot > 0:  # same noise draws for every model (common records, same generator)
            nz_fp = fps(nz, COMMON_THR, COMMON_THR, COMMON_THR).to_numpy()
            fp_reps = stats.boot_noise(nz_fp[None], stats.rng_for("fig3", "noise"), args.n_boot)[0]
        for b in labels:
            sel = (eq.bin == b).to_numpy()
            n = int(sel.sum())
            row = {"model": LABEL.get(m, m), "key": m, "bin": b, "n": n}
            row.update({f"n_{ds}": int((eq.dataset[sel] == ds).sum()) for ds in sets})
            if n:
                tp = int(ok[sel].sum())
                row.update(recall=tp / n, F1=f1(tp, n, fp))
                if args.n_boot > 0:
                    t, nn, _ = stats.boot_counts(ok[sel].to_numpy()[None], eq.event[sel], None,
                                                 stats.rng_for("fig3", b), args.n_boot)  # fmt: skip
                    row["recall_lo"], row["recall_hi"] = stats.interval(t[0] / nn)
                    row["F1_lo"], row["F1_hi"] = stats.interval(
                        stats.f1_from_counts(t[0], nn, fp_reps)
                    )
            bb = best[b]
            if bb is not None:
                row.update(mask=bb[0], P=bb[1], S=bb[2], F1_fit=bb[3], recall_fit=bb[4])
            rows.append(row)
        rows.append({"model": LABEL.get(m, m), "key": m, "bin": "noise", "n": len(nz), "fp": fp,
                     "noise_hours": hours, "fp_per_hour": fp / hours if hours else np.nan})  # fmt: skip
    tab = pd.DataFrame(rows)
    out = args.out or cfg["results_root"] / "f1_vs_sp_time.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out, index=False)
    eqtab = tab[tab.bin != "noise"]
    for col in ("recall", "F1", "F1_fit"):
        if col in eqtab:
            print(f"\n{col}")
            print(eqtab.pivot(index="model", columns="bin", values=col)
                  .reindex(columns=labels).round(3).to_string())  # fmt: skip
    print("\nnoise:", tab[tab.bin == "noise"][["model", "n", "fp", "fp_per_hour"]].to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
