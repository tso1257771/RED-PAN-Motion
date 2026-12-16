#!/usr/bin/env python
"""Static test: joint F1 of the RED-PAN models on the eight test sets, and the detector-trigger count
(Table II of the first submission; Table II of December 2026 is scored by score_table3.py).

Rule (Methods): per record only the trigger with the highest MEAN mask is scored (mask smoothed
over 10 samples, trigger_onset 0.1 - as written by run_static.py / run_noise.py).
  true positive   that trigger has mean mask >= 0.50, P >= 0.30 within 0.5 s and S >= 0.20
                  within 1.0 s of the labels
  false positive  a pooled-noise record whose single trigger passes the same joint rule
Precision of every dataset uses the pooled noise (92,213 records, 5 pools). Earthquake records:
those common to the compared models; noise records never enter the earthquake denominator.
Detector-trigger count: pooled-noise records whose single trigger has mean mask >= 0.50
(also reported: the older whole-record definition, any trigger_onset 0.3/0.3 trigger with peak >= 0.5).

Also reported: recall and the macro recall, the hours of pooled noise each model read (90 s per
record for the 90 s models, 60 s for RED-PAN; ``record_sec`` of the noise run when present) and the
joint false positives per hour, and, unless ``--n-boot 0``, bootstrap 95% intervals of each F1 and
recall, of the macro F1 and of the differences from ``--ref`` (rpm_bench/stats.py: earthquakes
resampled by event, the pooled noise by record, the same draws for every model and dataset).

Revision: ``real_noise`` gives the false positives per hour of the recorded noise alone. The 90 s
models read each 60 s STEAD test-noise trace after 30 s of spectrum-matched padding
(``STEAD_PAD_SEC``, build_stead_noise_test.py); for them the scored trigger of a STEAD record is
chosen among the triggers that end after the padding, and the padding is left out of the hours
(``fp_scored_in_padding``: false positives whose scored trigger lies wholly in the padding). The
F1 scores keep the false positives of the whole pooled noise.

Inputs: static/<model>/{ceed_nc,ceed_sc,crew,geonet,instance,romplus,stead_h5,tw}.csv (GeoNet: the
2013-2014 holdout earthquakes; its noise rows are not used) and noise/<model>/noisefp[_triggers]_<POOL>.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rpm_bench import config, stats
from rpm_bench.constants import P_TOL_SEC as P_TOL, S_TOL_SEC as S_TOL
from rpm_bench.results import NAME, POOLS, TABLE2_SETS, noise_csv, static_csv, write_json

M_THR, P_THR, S_THR = 0.50, 0.30, 0.20  # the deployment thresholds (mean mask, P, S)
SIXTY_S = ("redpan", "redpan_240107")  # the 60 s models read samples 3000:9000 of a STEAD record
STEAD_PAD_SEC = 30.0  # padding before each 60 s STEAD test-noise trace (build_stead_noise_test)


def best(df, key):
    """The highest-mean-mask row of each ``key`` (ties: the first in ``key`` order)."""
    return df.sort_values([key, "mask_mean"], ascending=[True, False]).drop_duplicates(
        key, keep="first"
    )


def joint_hit(t: pd.DataFrame) -> pd.Series:
    """Whether each noise trigger row passes the joint rule (a false positive)."""
    return (
        (t.trigger_idx >= 0)
        & (t.mask_mean >= M_THR)
        & (t.inside_max_P >= P_THR)
        & (t.inside_max_S >= S_THR)
    )


def real_noise_counts(trig: pd.DataFrame, pad_sec: float) -> tuple[int, int]:
    """(false positives on the recorded noise, false positives whose scored trigger lies wholly in
    the padding) of one pool's trigger rows whose records start with ``pad_sec`` s of padding. On
    the recorded noise, the scored trigger of a record is its best trigger that ends after the
    padding."""
    t = best(trig, "hdf5_index")
    in_pad = int((joint_hit(t) & (t.trigger_off_sec <= pad_sec)).sum())
    real = best(trig[trig.trigger_off_sec > pad_sec], "hdf5_index")
    return int(joint_hit(real).sum()), in_pad


def noise_stats(cfg, model) -> tuple[dict, pd.Series]:
    """Pooled-noise counts of a model, and its joint false positive per record (index pool/index)."""
    n = fp = det = det_old = fp_real = fp_pad = 0
    hours = hours_real = 0.0
    per_record = []
    for pool in POOLS:
        raw = pd.read_csv(noise_csv(cfg, model, pool))
        t = best(raw, "hdf5_index")
        n += len(t)
        hit = joint_hit(t)
        fp += int(hit.sum())
        per_record.append(pd.Series(hit.values, index=pool + "/" + t.hdf5_index.astype(str)))
        det += int(((t.trigger_idx >= 0) & (t.mask_mean >= M_THR)).sum())
        w = pd.read_csv(noise_csv(cfg, model, pool, triggers=False))
        det_old += int((w.det_trigger_max.fillna(0) >= 0.5).sum())
        if "record_sec" in w:
            pool_hours = float(w.record_sec.sum()) / 3600
        else:  # runs without record_sec: the window the model reads
            pool_hours = len(w) * (60.0 if model in SIXTY_S else 90.0) / 3600
        hours += pool_hours
        pad = STEAD_PAD_SEC if pool == "STEAD_test" and model not in SIXTY_S else 0.0
        if pad:
            r, p = real_noise_counts(raw, pad)
            fp_real, fp_pad = fp_real + r, fp_pad + p
        else:
            fp_real += int(hit.sum())
        hours_real += pool_hours - len(w) * pad / 3600
    if n == 0:
        raise SystemExit(
            f"no pooled-noise records for model {model} (noise/{model}/noisefp_triggers_<POOL>.csv)"
        )
    real = dict(joint_fp=fp_real, noise_hours=hours_real,
                fp_per_hour=fp_real / hours_real if hours_real else np.nan,
                fp_scored_in_padding=fp_pad)  # fmt: skip
    out = dict(n=n, joint_fp=fp, noise_hours=hours, fp_per_hour=fp / hours if hours else np.nan,
               detector_triggers=det, detector_triggers_old_definition=det_old,
               real_noise=real)  # fmt: skip
    return out, pd.concat(per_record)


def eq_ok(path) -> pd.Series:
    """Per earthquake record (index evid): whether its best trigger is a joint true positive."""
    d = pd.read_csv(
        path,
        low_memory=False,
        usecols=[
            "evid",
            "label_type",
            "n_triggers",
            "mask_mean",
            "P_pick_prob",
            "P_residual_sec",
            "S_pick_prob",
            "S_residual_sec",
        ],
    )
    b = best(d[d.label_type == "earthquake"], "evid")
    ok = (
        (b.n_triggers >= 1)
        & (b.mask_mean >= M_THR)
        & (b.P_pick_prob >= P_THR)
        & (b.P_residual_sec.abs() <= P_TOL)
        & (b.S_pick_prob >= S_THR)
        & (b.S_residual_sec.abs() <= S_TOL)
    )
    return pd.Series(ok.values, index=b.evid.values)


def bootstrap(cfg, oks: dict, nz: dict, models: list[str], ref: str, n_boot: int) -> dict:
    """Intervals of F1 and recall per dataset, of the macro F1 and of the differences from ``ref``;
    ``oks``: {dataset: {model: per-record true positives on the common records}}, ``nz``: {model:
    per-record pooled-noise false positives on the common records}."""
    fp = stats.boot_noise(np.stack([nz[m].to_numpy() for m in models]),
                          stats.rng_for("table2", "noise"), n_boot)  # fmt: skip
    out = {"n_boot": n_boot, "ref": ref, "events": {}}
    macro = {m: np.zeros(n_boot) for m in models}
    for ds, o in oks.items():
        names = o[models[0]].index
        ev = stats.events(cfg, ds, names)
        out["events"][ds] = dict(records=len(ev), events=len(set(ev)))
        ok = np.stack([o[m].to_numpy() for m in models])
        tp, n, _ = stats.boot_counts(ok, ev, None, stats.rng_for("table2", ds), n_boot)
        f1 = stats.f1_from_counts(tp, n, fp)
        reps = {m: f1[i] for i, m in enumerate(models)}
        out[ds] = stats.summarize(reps, ref)
        for i, m in enumerate(models):
            out[ds][m]["recall_ci"] = stats.interval(tp[i] / n)
            macro[m] += reps[m] / len(oks)
    out["macro"] = stats.summarize(macro, ref)
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument("--models", nargs="+", default=["edge", "rpm", "redpan"])
    p.add_argument("--ref", default="edge", help="reference model of the paired differences")
    p.add_argument("--n-boot", type=int, default=stats.N_BOOT, help="bootstrap draws (0 = none)")
    p.add_argument("--out-json", type=Path, default=None, help="also write the scores as JSON")
    args = p.parse_args()
    cfg = config.load(args.config)
    res = {"noise": {}, "f1": {}, "recall": {}, "n": {}}
    nz = {}
    for m in args.models:
        res["noise"][m], nz[m] = noise_stats(cfg, m)
    nz_common = sorted(set.intersection(*[set(v.index) for v in nz.values()]))
    if any(len(v) != len(nz_common) for v in nz.values()):
        print(f"warning: the models read different noise records; {len(nz_common)} are common "
              "(the counts above use each model's own records)")  # fmt: skip
    oks = {}
    for ds in TABLE2_SETS:
        o = {m: eq_ok(static_csv(cfg, m, ds)) for m in args.models}
        common = sorted(set.intersection(*[set(v.index) for v in o.values()]))
        if not common:
            raise SystemExit(
                f"{ds}: no earthquake record is common to the models {args.models} "
                f"(static/<model>/{ds}.csv)"
            )
        oks[ds] = {m: v.loc[common] for m, v in o.items()}
        res["n"][ds] = len(common)
        for m, v in oks[ds].items():
            tp = int(v.sum())
            fp = res["noise"][m]["joint_fp"]
            r = tp / len(common)
            prec = tp / (tp + fp) if tp + fp else 0.0
            res["f1"].setdefault(m, {})[ds] = 2 * prec * r / (prec + r) if prec + r else 0.0
            res["recall"].setdefault(m, {})[ds] = r
    for m in args.models:
        res["f1"][m]["macro"] = float(np.mean([res["f1"][m][d] for d in TABLE2_SETS]))
        res["recall"][m]["macro"] = float(np.mean([res["recall"][m][d] for d in TABLE2_SETS]))
    print(f"{'dataset':10s} {'n':>8s} " + " ".join(f"{m:>16s}" for m in args.models))
    for ds in list(TABLE2_SETS) + ["macro"]:
        print(
            f"{NAME.get(ds, 'Macro'):10s} {res['n'].get(ds, ''):>8} "
            + " ".join(f"{res['f1'][m][ds]:8.4f} ({res['recall'][m][ds]:.3f})" for m in args.models)
        )
    print("(F1 and, in brackets, recall)")
    for m, v in res["noise"].items():
        print(
            f"noise {m:8s} n={v['n']:,} joint FP={v['joint_fp']} ({100 * v['joint_fp'] / v['n']:.2f}%), "
            f"{v['fp_per_hour']:.3f} per hour of {v['noise_hours']:.1f} h; "
            f"detector-trigger records={v['detector_triggers']} "
            f"(old definition {v['detector_triggers_old_definition']})"
        )
        rn = v["real_noise"]
        print(
            f"      {m:8s} recorded noise only: joint FP={rn['joint_fp']}, "
            f"{rn['fp_per_hour']:.3f} per hour of {rn['noise_hours']:.1f} h "
            f"({rn['fp_scored_in_padding']} scored triggers wholly in the STEAD padding)"
        )
    if args.n_boot > 0:
        ref = args.ref if args.ref in args.models else args.models[0]
        nzc = {m: nz[m].loc[nz_common] for m in args.models}
        res["bootstrap"] = bootstrap(cfg, oks, nzc, args.models, ref, args.n_boot)
        b = res["bootstrap"]["macro"]
        print(f"macro F1 95% interval ({args.n_boot} draws; difference from {ref}):")
        for m in args.models:
            d = b[m].get(f"diff_vs_{ref}")
            extra = f"  diff {d['mean']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]" if d else ""
            print(f"{m:8s} [{b[m]['ci'][0]:.4f}, {b[m]['ci'][1]:.4f}]{extra}")
    if args.out_json:
        write_json(args.out_json, res)


if __name__ == "__main__":
    main()
