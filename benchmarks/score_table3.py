#!/usr/bin/env python
"""Table II: joint F1 on the six datasets shared with the pretrained PhaseNet and EQTransformer.

Protocol (``--protocol native``, the default): every model, the RED-PAN models included, reads each
whole record in windows of its own length that slide as in its release (``run_native.py``: the
SeisBench baselines with the ``annotate`` arguments of their weights and the record ends kept, the
RED-PAN models at a 10 s step with Gaussian weights), so all models see the same samples. Models
run by programs outside this repository are scored from their result files the same way
(``rpm_bench.extra``). Per record: the detection term is the peak of the detection output (PhaseNet: max(P, S)), and the scored
P and S picks are the highest peaks within 0.5 s and 1.0 s of the labels (on noise, the highest peaks
of the record), searched without the first and last 2 s of the record. TP = detection >= 0.3,
P >= 0.3 and S >= 0.3 with both picks within tolerance; FP = a noise record of the SAME dataset with
detection, P and S >= 0.3 (``fp_whole_record``: the same count when the record edges are searched
too). Records are those common to all scored models. ``--protocol static`` scores the RED-PAN models from their single windows with the
labeled P at 10% (``run_static.py``), as in the first submission, and each model on its own records.

STEAD: the 16,301 test.npy earthquakes that are not in the 90 s training/validation split, and the
23,526 official test noise records. GeoNet: the 70,583 earthquakes of the 2013-2014 holdout and, by
default, the 16,384 noise records of the GeoNet test split (``--geonet-noise holdout``: the
holdout's 22,479 noise records). RoSE: the 27,187 traces of the released test split with both
labels and finite samples (the loader skips 122 BH traces whose last sample is not finite), or
with ``--rose-labels manual`` the 9,569 of them whose two labels are both analyst picks rather
than picks of the RED-PAN 60 s release of 2024. CREW has no noise, and RoSE none by default, so
their F1 reflects recall; recall = F1 / (2 - F1). ``--rose-noise test`` counts the RoSE false
positives on the RoSE test noise windows (``rose_noise_test.csv``, the middle 60 s of each window),
the same windows and counts for ``--rose-labels manual``. These windows were kept only where four
pickers, the RED-PAN 60 s release of 2024 and PhaseNet+ among them, found no arrival.

Reported per model and dataset: F1, recall, precision, TP, FP, records, hours of noise and false
positives per hour of noise; macro F1 and macro recall over the six datasets; and, unless
``--n-boot 0``, bootstrap 95% intervals (rpm_bench/stats.py: earthquakes resampled by event, noise by
record, the same draws for every model) of each F1, the macro F1 and the differences from ``--ref``.
The events of STEAD, GeoNet and CREW records come from ``build_event_maps.py``.

``--pick-f1`` adds P and S pick F1 at the same threshold with no detection gate (rpm_bench/picks.py),
on the same records.

``--exclude`` drops the records of exclusion lists (rpm_bench.results.read_exclusions: CSVs of
``evid, label_type, native_csv, ...``, such as the test records whose event is in the training or
validation data of the 90 s models) from every model, before the common-record intersection and
the bootstrap; the JSON records the lists and the counts removed per dataset.

Inputs: native/<model>/{stead,geonet,geonet_noise_test,crew,tw,instance,rose}.csv for every model,
and rose_noise_test.csv with ``--rose-noise test`` (``--protocol static``:
static/<model>/{stead,stead_noise_test,geonet,geonet_test_noise,crew,tw,instance,romplus}.csv and ``_picks.csv`` for the RED-PAN models; the first submission's ROMPLUS
windows in place of RoSE, also for the baselines).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rpm_bench import config, extra, stats
from rpm_bench.constants import COMMON_THR, P_TOL_SEC, S_TOL_SEC
from rpm_bench.picks import pick_f1, within
from rpm_bench.results import (
    SHARED_SETS,
    exclusion_files,
    native_csv,
    picks_csv,
    read_exclusions,
    rose_manual_evids,
    shared_sets,
    static_csv,
    stead_heldout,
    write_json,
)

REDPAN_FAMILY = ("edge", "rpm", "redpan", "redpan_240107")
COLS = [
    "evid",
    "label_type",
    "mask_mean",
    "P_pick_prob",
    "S_pick_prob",
    "P_residual_sec",
    "S_residual_sec",
]
PICK_COLS = [c for c in COLS if c != "mask_mean"]
EXTRA = ["record_sec", "mask_peak_all", "P_pick_prob_all", "S_pick_prob_all"]  # when written
ALL_COLS = ["mask_peak_all", "P_pick_prob_all", "S_pick_prob_all"]
# record length (s) of the noise records of each dataset, when a run did not write ``record_sec``
NOISE_SEC = {"stead": 60.0, "geonet": 90.0, "tw": 90.0, "instance": 90.0, "rose": 60.0}
DEFAULT_MODELS = [
    "edge",
    "rpm",
    "redpan",
    "phasenet_stead",
    "phasenet_instance",
    "eqt_stead",
    "eqt_instance",
    *extra.joint_models(),
]


def pt(d):
    """The highest-mean-mask row of each record."""
    return d.sort_values(["evid", "mask_mean"], ascending=[True, False]).drop_duplicates(
        "evid", keep="first"
    )


def eq_hits(eq, m=COMMON_THR, pp=COMMON_THR, ss=COMMON_THR) -> pd.Series:
    """Per earthquake row: detection, P and S above threshold with both picks within tolerance."""
    return (
        (eq.mask_mean >= m)
        & (eq.P_pick_prob >= pp)
        & (eq.S_pick_prob >= ss)
        & within(eq.P_residual_sec, P_TOL_SEC)
        & within(eq.S_residual_sec, S_TOL_SEC)
    )


def nz_hits(nz, m=COMMON_THR, pp=COMMON_THR, ss=COMMON_THR) -> pd.Series:
    """Per noise row: detection, P and S above threshold (a false positive)."""
    return (nz.mask_mean >= m) & (nz.P_pick_prob >= pp) & (nz.S_pick_prob >= ss)


def joint(eq, nz, m=COMMON_THR, pp=COMMON_THR, ss=COMMON_THR, noise_sec=None) -> dict:
    """Joint F1, recall, precision and counts of one dataset (earthquake and noise rows, one per
    record). ``noise_sec``: length of each noise record in seconds (for false positives per hour)."""
    tp = int(eq_hits(eq, m, pp, ss).sum())
    fp = int(nz_hits(nz, m, pp, ss).sum()) if len(nz) else 0
    fn = len(eq) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    out = dict(
        f1=2 * p * r / (p + r) if p + r else 0.0,
        recall=r,
        precision=p,
        tp=tp,
        fp=fp,
        n_eq=len(eq),
        n_noise=len(nz),
    )
    if len(nz) and all(c in nz.columns for c in ALL_COLS):
        whole = (nz.mask_peak_all >= m) & (nz.P_pick_prob_all >= pp) & (nz.S_pick_prob_all >= ss)
        out["fp_whole_record"] = int(whole.sum())
    if len(nz) and noise_sec is not None:
        hours = (
            float(np.sum(noise_sec)) / 3600.0 if np.ndim(noise_sec) else len(nz) * noise_sec / 3600
        )
        out.update(noise_hours=hours, fp_per_hour=fp / hours if hours else float("nan"))
    return out


def _noise_sec(nz: pd.DataFrame, ds: str):
    if "record_sec" in nz.columns and nz.record_sec.notna().all():
        return nz.record_sec.to_numpy(float)
    return NOISE_SEC.get(ds)


def records(
    cfg, m, clean, noise, geonet_noise, picks=False, protocol="native", rose_noise="none"
) -> dict:
    """{dataset: (earthquake rows, noise rows)}, one row per record, for one model. ``picks`` (static
    protocol only): the RED-PAN ``_picks.csv`` rows that carry the scored picks of
    rpm_bench/picks.py instead of the highest-mean-trigger rows. ``rose_noise="test"``: the RoSE
    noise rows of ``rose_noise_test.csv``."""
    static = protocol == "static" and m in REDPAN_FAMILY
    if static:
        path = (lambda ds: picks_csv(cfg, m, ds)) if picks else (lambda ds: static_csv(cfg, m, ds))
    else:
        path = lambda ds: native_csv(cfg, m, ds)  # noqa: E731
    cols = PICK_COLS if (picks and static) else COLS

    def read(ds):
        f = path(ds)
        head = pd.read_csv(f, nrows=0).columns
        d = pd.read_csv(f, usecols=cols + [c for c in EXTRA if c in head], low_memory=False)
        d = d.drop_duplicates("evid") if (picks and static) else pt(d)
        d["evid"] = d.evid.astype(str)
        return d

    out = {}
    s = read("stead")
    eq = s[(s.label_type == "earthquake") & s.evid.isin(clean)]
    if static:
        n2 = read("stead_noise_test")
        nz = n2[n2.evid.isin(noise)]
    else:
        nz = s[(s.label_type == "noise") & s.evid.isin(noise)]
    out["stead"] = (eq, nz)
    g = read("geonet")
    if geonet_noise == "test":
        gn = read("geonet_test_noise" if static else "geonet_noise_test")
    else:
        gn = g
    out["geonet"] = (g[g.label_type == "earthquake"], gn[gn.label_type == "noise"])
    for ds in shared_sets(protocol)[2:]:
        d = read(ds)
        n = read("rose_noise_test") if ds == "rose" and rose_noise == "test" else d
        out[ds] = (d[d.label_type == "earthquake"], n[n.label_type == "noise"])
    return out


def common(recs: dict, models: list[str]) -> dict:
    """The records of every dataset that all ``models`` scored, in one order."""
    out = {}
    for ds in SHARED_SETS:
        eq_ids = sorted(set.intersection(*[set(recs[m][ds][0].evid) for m in models]))
        nz_ids = sorted(set.intersection(*[set(recs[m][ds][1].evid) for m in models]))
        for m in models:
            eq, nz = recs[m][ds]
            out.setdefault(m, {})[ds] = (
                eq.set_index("evid").loc[eq_ids].reset_index(),
                nz.set_index("evid").loc[nz_ids].reset_index(),
            )
    return out


def exclude(recs: dict, drop: dict, sets) -> dict:
    """Remove the listed records (``drop``: {dataset: names}) from every model's rows of ``sets``,
    in place. Returns {dataset: {"eq": n, "noise": n}} removed, counted on the first model. A list
    of a dataset that is not scored is reported and ignored."""
    removed = {}
    for by_ds in recs.values():
        for ds in sets:
            eq, nz = by_ds[ds]
            names = drop.get(ds, set())
            by_ds[ds] = (eq[~eq.evid.isin(names)], nz[~nz.evid.isin(names)])
            removed.setdefault(
                ds, dict(eq=len(eq) - len(by_ds[ds][0]), noise=len(nz) - len(by_ds[ds][1]))
            )
    for ds, names in drop.items():
        if ds in sets or not names:
            continue
        if ds == "ceed_polarity":  # the polarity list of the same folder: for the polarity scorers
            logging.info("%d listed CEED polarity records: not a Table II dataset", len(names))
        else:
            logging.warning("%d listed %s records ignored: not a scored dataset", len(names), ds)
    return removed


def bootstrap(cfg, recs: dict, models: list[str], ref: str, n_boot: int) -> dict:
    """Bootstrap intervals of each dataset's F1, the macro F1 and the differences from ``ref``."""
    out = {"n_boot": n_boot, "ref": ref, "events": {}}
    macro = {m: np.zeros(n_boot) for m in models}
    for ds in SHARED_SETS:
        eq0, nz0 = recs[models[0]][ds]
        ev = stats.events(cfg, ds, eq0.evid)
        out["events"][ds] = dict(
            records=len(ev),
            events=len(set(ev)),
            own_event=int(sum(e == n for e, n in zip(ev, eq0.evid))),
        )
        ok = np.stack([eq_hits(recs[m][ds][0]).to_numpy() for m in models])
        fp = np.stack([nz_hits(recs[m][ds][1]).to_numpy() for m in models]) if len(nz0) else None
        tp, n, fpc = stats.boot_counts(ok, ev, fp, stats.rng_for("table3", ds), n_boot)
        f1 = stats.f1_from_counts(tp, n, fpc)
        reps = {m: f1[i] for i, m in enumerate(models)}
        out[ds] = stats.summarize(reps, ref)
        for m in models:
            macro[m] += reps[m] / len(SHARED_SETS)
    out["macro"] = stats.summarize(macro, ref)
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument(
        "--protocol",
        choices=["native", "static"],
        default="native",
        help="native: every model slides over the whole record (default); static: the RED-PAN "
        "models' single label-placed windows, as in the first submission",
    )
    p.add_argument(
        "--geonet-noise",
        choices=["test", "holdout"],
        default="test",
        help="GeoNet false positives on the GeoNet test-split noise (16,384, default) or on the "
        "holdout's 22,479 noise records",
    )
    p.add_argument(
        "--pick-f1",
        action="store_true",
        help="also score P and S pick F1 (rpm_bench/picks.py) on the same records",
    )
    p.add_argument(
        "--pick-models",
        nargs="+",
        default=None,
        help="models for --pick-f1 (default: --models)",
    )
    p.add_argument(
        "--rose-labels",
        choices=["all", "manual"],
        default="all",
        help="RoSE records scored: all 27,187 (default), or only those whose P and S labels are "
        "both analyst picks (rpm_bench.results.rose_manual_evids; reads rose_root)",
    )
    p.add_argument(
        "--rose-noise",
        choices=["none", "test"],
        default="none",
        help="RoSE false positives: none (default) or on the RoSE test noise windows "
        "(native/<model>/rose_noise_test.csv, the middle 60 s of each window; also for "
        "--rose-labels manual, unscaled)",
    )
    p.add_argument(
        "--exclude",
        nargs="+",
        type=Path,
        default=None,
        metavar="LIST",
        help="exclusion lists (CSV: evid, label_type, native_csv, ...; a directory stands for its "
        "*_test_exclude.csv): drop the listed records of the named datasets from every model "
        "before scoring, e.g. the test records whose event is in the 90 s models' training data",
    )
    p.add_argument("--ref", default="edge", help="reference model of the paired differences")
    p.add_argument("--n-boot", type=int, default=stats.N_BOOT, help="bootstrap draws (0 = none)")
    p.add_argument("--out-json", type=Path, default=None, help="also write the scores as JSON")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config.load(args.config)
    sets = shared_sets(args.protocol)
    clean, noise = stead_heldout(cfg)
    recs = {m: records(cfg, m, clean, noise, args.geonet_noise, protocol=args.protocol,
                       rose_noise=args.rose_noise)
            for m in args.models}  # fmt: skip
    drop = read_exclusions(args.exclude) if args.exclude else {}
    removed = exclude(recs, drop, sets) if args.exclude else None
    if args.rose_labels == "manual" and "rose" in sets:
        keep = rose_manual_evids(cfg)
        for m in args.models:
            eq, nz = recs[m]["rose"]
            recs[m]["rose"] = (eq[eq.evid.isin(keep)], nz)
    if args.protocol == "native":
        recs = common(recs, args.models)
    res = {"protocol": args.protocol, "rose_labels": args.rose_labels, "rose_noise": args.rose_noise}
    if args.exclude:
        res["exclude"] = dict(
            lists=[str(f) for f in exclusion_files(args.exclude)], removed=removed
        )
    for m in args.models:
        row = {ds: joint(*recs[m][ds], noise_sec=_noise_sec(recs[m][ds][1], ds))
               for ds in sets}  # fmt: skip
        row["macro"] = float(np.mean([row[ds]["f1"] for ds in sets]))
        row["macro_recall"] = float(np.mean([row[ds]["recall"] for ds in sets]))
        res[m] = row
    print(f"{'model':18s} " + " ".join(f"{d:>9s}" for d in sets) + "    macro")
    for m in args.models:
        row = res[m]
        print(
            f"{m:18s} "
            + " ".join(f"{row[d]['f1']:9.4f}" for d in sets)
            + f"  {row['macro']:7.4f}"
        )
    print("recall:")
    for m in args.models:
        print(f"{m:18s} " + " ".join(f"{res[m][d]['recall']:9.4f}" for d in sets))
    print("noise FP per hour (edges searched too: FP count in brackets):")
    for m in args.models:
        print(f"{m:18s} " + " ".join(
            f"{res[m][d].get('fp_per_hour', float('nan')):7.2f}"
            f"[{res[m][d].get('fp_whole_record', '-')}]" for d in sets))  # fmt: skip
    print("records (eq, noise):", {d: (res[args.models[0]][d]["n_eq"],
                                       res[args.models[0]][d]["n_noise"]) for d in sets})  # fmt: skip
    if args.exclude:
        print("excluded (eq, noise):", {d: (removed[d]["eq"], removed[d]["noise"]) for d in sets})
    if args.n_boot > 0:
        if args.protocol != "native":
            logging.warning("bootstrap intervals need common records; use --protocol native")
        else:
            ref = args.ref if args.ref in args.models else args.models[0]
            res["bootstrap"] = bootstrap(cfg, recs, args.models, ref, args.n_boot)
            b = res["bootstrap"]["macro"]
            print(f"macro F1 95% interval ({args.n_boot} draws; difference from {ref}):")
            for m in args.models:
                d = b[m].get(f"diff_vs_{ref}")
                extra = (
                    f"  diff {d['mean']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]" if d else ""
                )
                print(f"{m:18s} [{b[m]['ci'][0]:.4f}, {b[m]['ci'][1]:.4f}]{extra}")
    if args.pick_f1:
        pk = {}
        pick_models = args.pick_models or args.models
        for m in pick_models:
            if args.protocol == "static" and m in REDPAN_FAMILY:
                r = records(cfg, m, clean, noise, args.geonet_noise, picks=True, protocol="static")
            else:
                r = recs[m] if m in recs else records(
                    cfg, m, clean, noise, args.geonet_noise, rose_noise=args.rose_noise
                )
            if args.exclude and r is not recs.get(m):  # rows read for the picks alone
                exclude({m: r}, drop, sets)
            pk[m] = {ds: {ph: pick_f1(*r[ds], ph, COMMON_THR) for ph in "PS"} for ds in sets}
            for ph in "PS":
                pk[m][f"macro_{ph}"] = float(np.mean([pk[m][ds][ph]["f1"] for ds in sets]))
        for ph in "PS":
            print(f"\n{ph} pick F1 (threshold {COMMON_THR}, no detection gate)")
            print(f"{'model':18s} " + " ".join(f"{d:>9s}" for d in sets) + "    macro")
            for m, r in pk.items():
                print(
                    f"{m:18s} "
                    + " ".join(f"{r[d][ph]['f1']:9.4f}" for d in sets)
                    + f"  {r[f'macro_{ph}']:7.4f}"
                )
        for m in pick_models:
            res.setdefault(m, {})["pick_f1"] = pk[m]
    if args.out_json:
        write_json(args.out_json, res)


if __name__ == "__main__":
    main()
