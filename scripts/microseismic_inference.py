"""P-S pairs of one station with the redpan60_microseismic checkpoint.

The model counts samples, not seconds: one sample is 0.01 s of model time. A
record at 1 or 2 kHz is therefore read as it is, without resampling, so one
6000-sample window covers 6 s at 1 kHz and an S-P of a few tenths of a second
spans tens of samples. The same record decimated to 100 Hz loses most of these
events.

Steps, as the checkpoint was trained and scored:
  1. components in the order horizontal, horizontal, vertical; a one-component
     record (a DAS channel) fills all three inputs;
  2. demean and band-pass 1-45 Hz of model time (10-450 Hz at 1 kHz);
  3. sliding 6000-sample windows, each z-scored per channel (``mode="sliding"``);
  4. pairs from ``detect_events_joint`` with the checkpoint's gate: the mean
     detector over a trigger, the largest P and the largest S inside it must
     reach (0.5, 0.6, 0.4).

At 1 kHz the model does not pair a P and an S more than about 3 s apart; read
such a record at a lower rate as well (decimate it first) to catch farther
earthquakes. Ordinary 100 Hz earthquake records can be read as they are.

    PYTHONPATH=. python scripts/microseismic_inference.py --data 'hour/*.MDSA5.*.SAC' \
        --out pairs.csv [--device cuda]
"""
import argparse
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import torch

from redpan_motion import REDPANPredictor, bandpass_for_model, detect_events_joint
from redpan_motion.sp_thresholds import resolve_table

CKPT = "redpan60_microseismic"
MODEL_DT = 0.01                       # model time per sample, at any record rate
ORDER = {"E": 0, "1": 0, "N": 1, "2": 1, "Z": 2, "3": 2}


def read_station(pattern):
    """(3, T) float64 in horizontal, horizontal, vertical order, the start time,
    the sample rate and the id (NET.STA.LOC.CH) of one station's files."""
    st = obspy.read(pattern)
    st.merge(method=1, fill_value=0)
    rates = {tr.stats.sampling_rate for tr in st}
    if len(rates) != 1:
        raise SystemExit(f"traces at several sample rates: {sorted(rates)}")
    t0 = max(tr.stats.starttime for tr in st)
    t1 = min(tr.stats.endtime for tr in st)
    st.trim(t0, t1)
    n = min(tr.stats.npts for tr in st)
    rows = {}
    for tr in st:
        k = ORDER.get(tr.stats.channel[-1].upper())
        if k is not None:
            rows[k] = tr.data[:n].astype(np.float64)
    if not rows:
        raise SystemExit("no E/N/Z (or 1/2/3) component")
    x = np.stack([rows.get(k, rows[max(rows)]) for k in range(3)])   # a missing row copies the last
    return x, t0, rates.pop(), st[0].id[:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="files of one station, any ObsPy format")
    ap.add_argument("--out", default="microseismic_pairs.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    x, t0, rate, sid = read_station(args.data)
    pred = REDPANPredictor.from_checkpoint(CKPT, device=args.device)
    if x.shape[1] < pred.pred_npts:
        raise SystemExit(f"record of {x.shape[1]} samples is shorter than one window")
    xb = bandpass_for_model(x, MODEL_DT, 1.0, 45.0)
    picker, detector = pred.predict_array(xb, mode="sliding")

    gate = resolve_table(CKPT)
    det_thr, p_thr, s_thr = gate["default"]
    pairs = detect_events_joint(picker[:, 0], picker[:, 1], detector[:, 0], MODEL_DT,
                                p_thr, s_thr, det_thr, sp_thresholds=gate)
    df = pd.DataFrame(
        [{"id": sid, "p_time": str(t0 + p / rate), "s_time": str(t0 + s / rate),
          "sp_sec": (s - p) / rate, "p_prob": pv, "s_prob": sv, "rate_hz": rate}
         for p, pv, s, sv in pairs],
        columns=["id", "p_time", "s_time", "sp_sec", "p_prob", "s_prob", "rate_hz"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{sid}: {x.shape[1] / rate:.1f} s at {rate:g} Hz -> {len(df)} P-S pairs -> {args.out}")


if __name__ == "__main__":
    main()
