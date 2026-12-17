#!/usr/bin/env python
"""Score the streaming replay (run_streaming.py outputs).

For each model, sweep P probability (0.1-0.8), mask probability (0.0-0.8) and minimum delay
(0.1-1.0 s): an earthquake station record is detected when one of its windows has a pick
satisfying the thresholds and the minimum delay <= delay <= 3 s, and its delay is the smallest
delay of those windows (the first submission's rule); a noise false positive is a distinct noise
trigger (network, station, record, pick time to 0.01 s). Reports

  best-F1    the best F1 over the whole grid, with its operating point and mean delay
  fire-ASAP  the best F1 with the minimum delay fixed at 0.1 s (the delay reported in the text)

on the full noise set (4,370 records) and on the 800-record subset of
``data/eew_matched800_noise.txt`` (the 800 noise records the original 60 s RED-PAN replay was
run on; scores on this subset are comparable with that replay).

Revision outputs (key ``revision`` of the JSON; the grid outputs above are kept unchanged):

  span        noise replayed over the same span for every model: windows ending at least 90 s after
              the record start (the 60 s RED-PAN otherwise also replays 60-90 s), and the hours of
              noise replayed (from the window end times)
  fixed       one operating point for every model (``--fixed P M DMIN``, default 0.3 0.3 0.1)
  earliest    at the fixed and fire-ASAP points (``at_point``), a detected record is scored at its
              earliest report, the first window that satisfies the thresholds, not at the window
              with its smallest delay (the pick can move between windows, so a later window can
              have a smaller delay). ``report_after_p`` is the mean report time after the catalog
              P: every earthquake replay starts with the window that ends ``PRE_P_SEC`` (1 s)
              before it, so window k reports at 0.05 k - 1 s
  merged      ``fp_merged``: noise false triggers when the picks of one record that lie within
              ``MERGE_SEC`` (0.5 s) of the previous pick are one trigger (a pick that moves by
              0.01 s between windows is otherwise counted twice)
  once        ``asap_once`` (Table IV): the fire-ASAP search with every false trigger counted once (the
              ``merged`` count), and the scores of its point with this count
  wide grid   ``asap_wide_grid``: the fire-ASAP search with mask thresholds up to 0.99
              (``M_PROB_WIDE``), to check whether the F1 maximum lies at the edge of the grid
  cadence     at the fixed point and at each model's fire-ASAP point: predictions updated every
              ``interval`` s instead of 0.05 s, the shortest multiple of 0.05 s not below the
              model's single-core Jetson latency (``LATENCY_MS``, Table IV; ``--latency-ms``). The
              0.05 s windows are subsampled at every phase and the scores averaged over the phases;
              ``delay_with_latency`` and ``report_after_p_with_latency`` add the latency.

Reads ``<results_root>/streaming/<model>/{eq,noise}/*.csv`` (``--noise-subdir noise_mask`` for the
60 s models' ``run_streaming.py --noise-mask mask`` variant).

Example:
    python score_streaming.py --models edge rpm redpan --out-json results/streaming_scores.json
"""

from __future__ import annotations

import argparse
import math
import os
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from rpm_bench import config
from rpm_bench.results import write_json

P_PROB = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
M_PROB = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
M_PROB_WIDE = M_PROB + [0.85, 0.9, 0.95, 0.99]  # revision check of the grid edge
DELAY_MIN = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DMAX = 3.0
PRE_P_SEC = 1.0  # the first earthquake window ends 1 s before the catalog P (run_streaming.py)
MERGE_SEC = 0.5  # noise picks of one record closer than this to the previous pick: one trigger
NAMES = {
    "edge": "Edge-RED-PAN-Motion",
    "rpm": "RED-PAN-Motion",
    "redpan": "RED-PAN (2022 paper)",
    "redpan_240107": "RED-PAN (240107)",
}
MATCHED_FILE = Path(__file__).resolve().parent / "data" / "eew_matched800_noise.txt"
STEP = 0.05  # replay cadence (s): one window every 0.05 s
WINDOW_SEC = {"edge": 90.0, "rpm": 90.0, "redpan": 60.0, "redpan_240107": 60.0}
# median single-core latency on the Jetson Nano (ms; Table IV, FP32)
LATENCY_MS = {"edge": 117.3, "rpm": 329.3, "redpan": 63.6, "redpan_240107": 63.6}


def gather(d, subset=None) -> pd.DataFrame:
    """All replay CSVs of a directory (only the file names in ``subset`` if given), with
    ``network``, ``evid`` and the station-record key ``ID`` added."""
    dfs = []
    for f in sorted(glob(os.path.join(d, "*.csv"))):
        bn = os.path.basename(f)
        if subset is not None and bn not in subset:
            continue
        net = bn.split("_")[0]
        ev = bn.split("_")[1].replace(".csv", "") if "_" in bn else bn.replace(".csv", "")
        x = pd.read_csv(f, sep="\t")
        x["network"] = net
        x["evid"] = ev
        x["ID"] = net + "_" + x["station_id"].astype(str) + "_" + ev
        dfs.append(x)
    if not dfs:
        raise FileNotFoundError(f"no replay CSVs in {d}")
    return pd.concat(dfs, ignore_index=True)


def epoch_seconds(times: pd.Series) -> pd.Series:
    """Seconds since 1970 of parsed datetimes. Cast to nanoseconds first: pandas 2 parses strings
    to datetime64[ns], pandas 3 to datetime64[us], and ``astype("int64")`` returns the raw count
    in that unit (identical to the manuscript code on pandas 2.2.2)."""
    return times.astype("datetime64[ns]").astype("int64") / 1e9


def score(eqdf, nzdf, m_prob=M_PROB, once=False):
    """(earthquake station records, best-F1 record, fire-ASAP record) over the threshold grid
    (mask thresholds ``m_prob``); a record is (F1, recall, precision, mean delay, TP, FP,
    P threshold, mask threshold, min delay). The delay of a detected station record is its smallest
    qualifying delay, as in the first submission; ``at_point`` scores the earliest report. ``once``:
    count each false trigger once (``merged_triggers``)."""
    total = eqdf.ID.nunique()
    eqf = eqdf[(eqdf.delay >= 0) & (eqdf.delay <= DMAX)]
    nzf = nzdf[(nzdf.delay >= 0) & (nzdf.delay <= DMAX)].copy()
    nzf["inf_t"] = epoch_seconds(pd.to_datetime(nzf["inference_endtime"]))
    best = best01 = None
    for pp in P_PROB:
        eqp = eqf[eqf.P_probability >= pp]
        nzp = nzf[nzf.P_probability >= pp]
        for mp in m_prob:
            eqm = eqp[eqp.Mask_probability >= mp]
            nzm = nzp[nzp.Mask_probability >= mp]
            for dmin in DELAY_MIN:
                fe = eqm[eqm.delay >= dmin]
                trg = fe.loc[fe.groupby("ID")["delay"].idxmin()] if len(fe) else fe
                tp = len(trg)
                fnz = nzm[nzm.delay >= dmin]
                fp = merged_triggers(fnz) if once else (
                    (
                        fnz.assign(tt=(fnz.inf_t - fnz.delay).round(2))
                        .groupby(["network", "station_id", "evid", "tt"])
                        .ngroups
                    )
                    if len(fnz)
                    else 0
                )
                r = tp / total
                p = tp / (tp + fp) if tp + fp else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                rec = (f1, r, p, float(trg.delay.mean()) if tp else -1, tp, fp, pp, mp, dmin)
                if best is None or f1 > best[0]:
                    best = rec
                if abs(dmin - 0.1) < 1e-9 and (best01 is None or f1 > best01[0]):
                    best01 = rec
    return total, best, best01


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with the window end in seconds (``inf_t``) and the window index ``k`` of each station
    record (0 = its first window)."""
    df = df.copy()
    df["inf_t"] = epoch_seconds(pd.to_datetime(df["inference_endtime"]))
    df["k"] = np.round((df.inf_t - df.groupby("ID").inf_t.transform("min")) / STEP).astype(int)
    return df


def equal_span(nz: pd.DataFrame, window_sec: float, start_sec: float = 90.0) -> pd.DataFrame:
    """Noise windows ending at least ``start_sec`` after the record start (the first window ends
    ``window_sec`` after it), with ``k`` renumbered from the first kept window."""
    skip = int(round((start_sec - window_sec) / STEP))
    out = nz[nz.k >= skip].copy()
    out["k"] -= skip
    return out


def noise_hours(nz: pd.DataFrame) -> float:
    """Hours of noise replayed: per station record, the span of its window ends plus one step."""
    g = nz.groupby("ID").inf_t
    return float(((g.max() - g.min()) + STEP).sum()) / 3600


def merged_triggers(n: pd.DataFrame) -> int:
    """Noise false triggers of the qualifying rows ``n`` (with ``inf_t``) when the picks of one
    record that lie within ``MERGE_SEC`` of the previous pick are one trigger."""
    if not len(n):
        return 0
    rec = ["network", "station_id", "evid"]
    t = n.assign(tt=n.inf_t - n.delay).sort_values(rec + ["tt"])
    new_record = t[rec].ne(t[rec].shift()).any(axis=1)
    return int((new_record | (t.tt.diff() > MERGE_SEC)).sum())


def at_point(eq, nz, total, pp, mp, dmin, step=1, phase=0, once=False) -> dict:
    """Scores at one operating point, with only the windows ``k % step == phase`` (``eq``, ``nz``
    from ``prepare``; ``total``: earthquake station records). A detected record is scored at its
    earliest report, the first window that satisfies the thresholds. ``once``: F1 and precision with
    each false trigger counted once."""
    e = eq[(eq.k % step == phase) & (eq.delay >= dmin) & (eq.delay <= DMAX)
           & (eq.P_probability >= pp) & (eq.Mask_probability >= mp)]  # fmt: skip
    trg = e.loc[e.groupby("ID")["k"].idxmin()] if len(e) else e
    n = nz[(nz.k % step == phase) & (nz.delay >= dmin) & (nz.delay <= DMAX)
           & (nz.P_probability >= pp) & (nz.Mask_probability >= mp)]  # fmt: skip
    trig = n.assign(tt=(n.inf_t - n.delay).round(2))  # a trigger: one station record, pick time
    fp = trig.groupby(["network", "station_id", "evid", "tt"]).ngroups if len(n) else 0
    merged = merged_triggers(n)
    tp = len(trg)
    r = tp / total
    fp_used = merged if once else fp
    prec = tp / (tp + fp_used) if tp + fp_used else 0.0
    nan = float("nan")
    return dict(f1=2 * prec * r / (prec + r) if prec + r else 0.0, recall=r, precision=prec,
                delay=float(trg.delay.mean()) if tp else nan,
                report_after_p=float((trg.k * STEP - PRE_P_SEC).mean()) if tp else nan,
                tp=tp, fp=fp, fp_merged=merged)  # fmt: skip


def cadence(eq, nz, total, point, latency_ms, once=False) -> dict:
    """``at_point`` with predictions every ``interval`` s (>= the latency), averaged over phases."""
    step = max(1, math.ceil(latency_ms / 1000 / STEP - 1e-9))
    runs = [at_point(eq, nz, total, *point, step=step, phase=ph, once=once) for ph in range(step)]
    out = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0]}
    lat = latency_ms / 1000
    out.update(interval=step * STEP, latency=lat, delay_with_latency=out["delay"] + lat,
               report_after_p_with_latency=out["report_after_p"] + lat, phases=step)  # fmt: skip
    return out


def revision(eq_raw, nz_raw, key, fixed, latency_ms) -> dict:
    """The revision outputs of one model on one noise set (see the module docstring)."""
    eq = prepare(eq_raw)
    nz = equal_span(prepare(nz_raw), WINDOW_SEC.get(key, 90.0))
    total = eq.ID.nunique()
    hours = noise_hours(nz)
    out = {"noise_hours": hours, "n_noise": int(nz.ID.nunique())}
    _, _, asap = score(eq_raw, nz)
    _, _, wide = score(eq_raw, nz, m_prob=M_PROB_WIDE)
    _, _, one = score(eq_raw, nz, once=True)
    points = {"fixed": tuple(fixed), "asap": tuple(asap[6:9]), "asap_wide_grid": tuple(wide[6:9]),
              "asap_once": tuple(one[6:9])}  # fmt: skip
    for name, pt in points.items():
        once = name == "asap_once"
        r = at_point(eq, nz, total, *pt, once=once)
        r["point"] = list(pt)
        c = cadence(eq, nz, total, pt, latency_ms, once=once)
        for x in (r, c):
            x["fp_per_hour"] = x["fp"] / hours if hours else float("nan")
            x["fp_merged_per_hour"] = x["fp_merged"] / hours if hours else float("nan")
        out[name] = {"every_0.05s": r, "cadence": c}
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(ap)
    ap.add_argument("--models", nargs="+", default=["edge", "rpm", "redpan"], choices=list(NAMES))
    ap.add_argument(
        "--noise-subdir",
        default="noise",
        help="sub-directory of streaming/<model>/ with the noise replay (default noise; "
        "noise_mask for run_streaming.py --noise-mask mask on the 60 s models)",
    )
    ap.add_argument(
        "--fixed",
        type=float,
        nargs=3,
        default=[0.3, 0.3, 0.1],
        metavar=("P", "M", "DMIN"),
        help="the fixed operating point: P and mask thresholds and minimum delay (s)",
    )
    ap.add_argument(
        "--latency-ms",
        type=float,
        nargs="+",
        default=None,
        help="per-model latency (ms) for the update interval, in --models order (default: Table IV)",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="also write the scores as JSON")
    args = ap.parse_args()
    if args.latency_ms is not None and len(args.latency_ms) != len(args.models):
        ap.error("--latency-ms needs one value per model")
    latency = dict(zip(args.models, args.latency_ms or [LATENCY_MS[m] for m in args.models]))
    cfg = config.load(args.config)
    root = cfg["results_root"] / "streaming"
    with open(MATCHED_FILE) as fh:
        matched = {ln.strip() for ln in fh if ln.strip()}

    res = {}
    for noise_set, subset in (("full noise", None), ("matched 800", matched)):
        print(f"\n### {noise_set}")
        for key in args.models:
            eq = gather(str(root / key / "eq"))
            nz = gather(str(root / key / args.noise_subdir), subset)
            total, b, a = score(eq, nz)
            res.setdefault(noise_set, {})[key] = {
                "best": list(b),
                "asap": list(a),
                "n_eq": total,
                "n_noise": int(nz.ID.nunique()),
            }
            for lab, x in (("best-F1", b), ("fire-ASAP", a)):
                print(
                    f"{NAMES[key]:24s} {lab:9s} F1={x[0]:.4f} R={x[1]:.4f} P={x[2]:.4f} delay={x[3]:.3f}s "
                    f"FP={x[5]} @P{x[6]}/M{x[7]}/d{x[8]}  ({total} eq-sta, {nz.ID.nunique()} noise)"
                )
            rv = revision(eq, nz, key, args.fixed, latency[key])
            res[noise_set][key]["revision"] = rv
            for name in ("fixed", "asap", "asap_wide_grid", "asap_once"):
                r, c = rv[name]["every_0.05s"], rv[name]["cadence"]
                print(
                    f"{'':24s} {name:5s} @{r['point']} equal span {rv['noise_hours']:.1f} h: "
                    f"F1={r['f1']:.4f} P={r['precision']:.4f} delay={r['delay']:.3f}s "
                    f"after P={r['report_after_p']:.3f}s FP/h={r['fp_per_hour']:.2f} "
                    f"(merged {r['fp_merged_per_hour']:.2f}) | every {c['interval']:.2f} s: "
                    f"F1={c['f1']:.4f} delay+latency={c['delay_with_latency']:.3f}s "
                    f"after P+latency={c['report_after_p_with_latency']:.3f}s "
                    f"FP/h={c['fp_per_hour']:.2f} (merged {c['fp_merged_per_hour']:.2f})"
                )
    if args.out_json:
        write_json(args.out_json, res)


if __name__ == "__main__":
    main()
