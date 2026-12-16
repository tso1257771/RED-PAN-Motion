#!/usr/bin/env python
"""AMBER column of Table II: joint and pick F1 on the downhole microseismic records.

Reads native/<model>/amber.csv and amber_1khz.csv (``run_native.py --dataset amber --edges line``)
and scores them with the rule of Table II (score_table3.py, rpm_bench/picks.py; threshold 0.3). The
records are read as if sampled at 100 Hz, so one second of model time is 50 ms at 2 kHz and 100 ms
at 1 kHz, and the P and S tolerances (0.5 and 1.0 s) are 25 and 50 ms, or 50 and 100 ms. The mean
absolute errors of the correct picks are printed in real milliseconds. The last column is the joint
F1 without the records of PNR-1 and PNR-2, the two datasets of the Preston New Road site.

Example:
    python run_native.py --model rpm --dataset amber --edges line
    python score_amber.py --models rpm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rpm_bench import config, datasets, models
from rpm_bench.constants import COMMON_THR, DT
from rpm_bench.picks import pick_f1
from rpm_bench.results import write_json
from score_table3 import joint

RATE_HZ = {"amber": 2000.0, "amber_1khz": 1000.0}
PNR = ("pnr-1", "pnr-2")
MODELS = [m for m in models.MODEL_KEYS if m != "redpan_240107"] + [
    "phasenet_stead",
    "phasenet_instance",
    "eqt_stead",
    "eqt_instance",
]


def score(df: pd.DataFrame, site: pd.Series, rate_hz: float) -> dict:
    """Scores of one model at one rate. ``site``: evid -> AMBER dataset name."""
    eq, nz = df[df.label_type == "earthquake"], df[df.label_type == "noise"]
    out = {"joint": joint(eq, nz)}
    for ph in "PS":
        hit = eq[eq[f"{ph}_pick_prob"] >= COMMON_THR][f"{ph}_residual_sec"].dropna()
        out[ph] = pick_f1(eq, nz, ph, COMMON_THR)
        out[ph]["mae_ms"] = float(hit.abs().mean()) / DT / rate_hz * 1000.0
    rest = ~df.evid.map(site).isin(PNR)
    out["joint_without_pnr"] = joint(eq[rest[eq.index]], nz[rest[nz.index]])
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--datasets", nargs="+", choices=tuple(RATE_HZ), default=["amber"])
    p.add_argument("--out-json", type=Path, default=None, help="also write the scores as JSON")
    args = p.parse_args()
    cfg = config.load(args.config)
    rec = datasets.amber_records(cfg["amber_root"])
    site = rec.set_index("evid")["dataset"]
    res = {}
    for ds in args.datasets:
        print(f"{ds} (read at {RATE_HZ[ds]:g} Hz)")
        print(f"{'model':18s} {'joint':>7s} {'P':>7s} {'S':>7s} {'P ms':>6s} {'S ms':>6s} "
              f"{'n_eq':>6s} {'n_noise':>7s} {'FP':>5s} {'no PNR':>7s}")  # fmt: skip
        for m in args.models:
            df = pd.read_csv(cfg["results_root"] / "native" / m / f"{ds}.csv")
            if set(df.evid) != set(site.index) or df.evid.duplicated().any():
                raise SystemExit(f"{m} {ds}: the rows are not the {len(rec)} records of the split")
            r = res.setdefault(ds, {})[m] = score(df, site, RATE_HZ[ds])
            j = r["joint"]
            print(f"{m:18s} {j['f1']:7.4f} {r['P']['f1']:7.4f} {r['S']['f1']:7.4f} "
                  f"{r['P']['mae_ms']:6.2f} {r['S']['mae_ms']:6.2f} {j['n_eq']:6d} {j['n_noise']:7d} "
                  f"{j['fp']:5d} {r['joint_without_pnr']['f1']:7.4f}")  # fmt: skip
    if args.out_json:
        write_json(args.out_json, res)


if __name__ == "__main__":
    main()
