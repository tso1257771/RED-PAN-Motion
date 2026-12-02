#!/usr/bin/env python
"""RED-PAN-Motion daily worker: one day of a day archive, one share of its instruments.

Runs the model over every instrument of one day and writes one redpan_picks CSV
per instrument (the 15 columns of ``redpan_motion.picks.COLUMNS``):

    <out>/<YYYY>/<JJJ>/picks_<NET>.<STA>.<LOC>.<CHN2>.csv

Run it alone for one day, or through ``multiprocess_redpan_motion.py``, which runs
it for many days and shares in parallel and starts a new process for every one,
so the memory of each day is returned to the system when the day is done.

Archive layout read by ``list_instruments`` (``redpan_motion.group_instruments``):

    <datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>

For another layout, change ``list_instruments`` only: it returns, per instrument,
a glob that ``obspy.read`` opens.

Per instrument:
  1. read and merge the day, gaps interpolated, and resample to 100 Hz if needed;
  2. with less than 90 s of data the instrument is left for a later run while the
     day can still grow, and gets a CSV with no picks once the day is over;
  3. cut the day to [00:00 - 60 s, 24:00 + 180 s] and pad every component to that
     grid; a component that starts late is padded at the front, so times hold;
  4. a missing component copies the last one present; without a vertical there is
     no polarity, and an incomplete instrument gets no amplitudes;
  5. the model reads all three components high-passed at 1 Hz, and the raw
     vertical for polarity, in one pass over the day (``--mode single``);
  6. picks and amplitudes as ``picks_to_dataframe``; amplitudes need
     ``<xml-dir>/<NET>.<STA>.xml``.

Resume: an instrument with a CSV is skipped, and a CSV is written to a temporary
name and then renamed, so a killed run leaves no partial file. When every
instrument of the day has its CSV, ``<out>/<YYYY>/<JJJ>/.done`` is written, and the
multiprocess script skips that day.

    PYTHONPATH=. python scripts/daily/redpan_motion_daily.py --datadir /data/archive \\
        --out outputs/redpan_picks -y 2024 -j 100 [-i 0 -n 1] [--xml-dir stationxml/]
"""
import argparse
import logging
import os
import sys

import numpy as np
import obspy
import pandas as pd
import torch
from obspy import UTCDateTime

from redpan_motion import (
    CH_Z,
    REDPANPredictor,
    apply_sensitivity,
    group_instruments,
    highpass,
    picks_to_dataframe,
)
from redpan_motion.picks import COLUMNS
from redpan_motion.response import stream_to_enz_array
from redpan_motion.utils.waveform import align_wf_starttime, sac_len_complement

log = logging.getLogger("redpan_motion_daily")

FS = 100.0                     # the model's sample rate
PRE_SEC, POST_SEC = 60, 180    # the day is read from 00:00 - 60 s to 24:00 + 180 s
MIN_REAL_SEC = 90              # less real data than this is not read
FINAL_AFTER_SEC = 2 * 3600     # the day can no longer grow this long after 24:00
SENS_BAND = (3.0, 45.0)        # band of the sensitivity-corrected copy used for SNR
ENZ = {"E": 0, "1": 0, "N": 1, "2": 1, "Z": 2, "3": 2}


def list_instruments(datadir, year, jday):
    """``{"NET.STA.LOC.CHN2": glob}`` for every instrument of the day, 1-3 components."""
    groups = group_instruments(datadir, year, jday, min_comps=1)
    return {".".join(key): g for key, g in sorted(groups.items())}


def day_is_final(year, jday):
    """True once the day's archive can no longer grow."""
    end = UTCDateTime(year=year, julday=jday) + 86400
    return UTCDateTime() > end + FINAL_AFTER_SEC


def write_csv(df, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def one_trace_per_component(st):
    """Keep, per E/N/Z row, the channel with the most samples (two channel codes can
    map to one row, e.g. HH1 and HHN on the day a station is renamed)."""
    npts = {}
    for tr in st:
        k = ENZ.get(tr.stats.channel[-1].upper())
        if k is not None:
            npts.setdefault(k, {}).setdefault(tr.stats.channel, 0)
            npts[k][tr.stats.channel] += tr.stats.npts
    keep = {max(chans, key=chans.get) for chans in npts.values()}
    return obspy.Stream([tr for tr in st if tr.stats.channel in keep])


class DayWorker:
    def __init__(self, args):
        self.args = args
        self.pred = REDPANPredictor.from_checkpoint(args.ckpt, device=args.device)
        self.inventories = {}

    def inventory(self, net, sta):
        if not self.args.xml_dir:
            return None
        if (net, sta) not in self.inventories:
            xml = os.path.join(self.args.xml_dir, f"{net}.{sta}.xml")
            inv = obspy.read_inventory(xml) if os.path.exists(xml) else None
            self.inventories[(net, sta)] = inv
        return self.inventories[(net, sta)]

    def run(self, wfid, pattern, out_file):
        """Pick one instrument and write its CSV. Returns the number of P-S pairs,
        or None when the instrument is left for a later run."""
        a = self.args
        day = UTCDateTime(year=a.year, julday=a.julday)
        t0, t1 = day - PRE_SEC, day + 86400 + POST_SEC
        npts = int(round((t1 - t0) * FS))

        st = obspy.read(pattern)
        st = one_trace_per_component(obspy.Stream([tr for tr in st if tr.stats.npts > 0]))
        st.merge(fill_value="interpolate")
        if any(tr.stats.sampling_rate != FS for tr in st):
            st.detrend("demean").detrend("linear").resample(FS)
        real = max((tr.stats.npts for tr in st), default=0)
        if real < MIN_REAL_SEC * FS:
            if not day_is_final(a.year, a.julday):
                log.info("%s: %.0f s of data, the day can still grow; left for later",
                         wfid, real / FS)
                return None
            write_csv(pd.DataFrame(columns=COLUMNS), out_file)
            log.info("%s: %.0f s of data on a finished day -> no picks", wfid, real / FS)
            return 0

        align_wf_starttime(st, target_starttime=t0)
        st = st.slice(t0, t1)
        raw_st = st.copy()
        sac_len_complement(raw_st, max_length=npts, pad_mode="zero")
        raw = stream_to_enz_array(raw_st)                 # (3, npts) counts, E N Z
        present = [c for c in range(3) if np.any(raw[c])]
        if not present:                                   # the whole day is zeros
            write_csv(pd.DataFrame(columns=COLUMNS), out_file)
            log.info("%s: all components zero -> no picks", wfid)
            return 0
        for c in range(3):
            if c not in present:
                raw[c] = raw[present[-1]]
        complete, has_z = len(present) == 3, CH_Z in present

        net, sta = wfid.split(".")[:2]
        inv = self.inventory(net, sta)
        wf_so = None
        if inv is not None:
            sens = st.copy().detrend("demean").filter(
                "bandpass", freqmin=SENS_BAND[0], freqmax=SENS_BAND[1])
            if not apply_sensitivity(sens, inv):
                log.warning("%s: sensitivity correction incomplete", wfid)
            sac_len_complement(sens, max_length=npts)
            wf_so = stream_to_enz_array(sens)

        picker, detector, polarity = self.pred.predict_arrays(
            highpass(raw, a.hp_freq, 1.0 / FS), mode=a.mode, z_raw=raw[CH_Z])
        df = picks_to_dataframe(
            picker, detector, polarity if has_z else None, raw_st[0].stats.starttime, wfid,
            raw_counts=raw, wf_sensonly=wf_so, inv=inv, dt=1.0 / FS,
            amplitude=inv is not None and complete,
            p_pick_thr=a.p_thr, s_pick_thr=a.s_thr, det_thr=a.det_thr)
        write_csv(df, out_file)
        return len(df) // 2


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RED-PAN-Motion daily worker (one day, one share)")
    ap.add_argument("-y", "--year", type=int, help="default: yesterday (UTC)")
    ap.add_argument("-j", "--julday", type=int, help="day of year; default: yesterday (UTC)")
    ap.add_argument("-i", "--share", type=int, default=0, help="this worker's share, 0..n-1")
    ap.add_argument("-n", "--shares", type=int, default=1, help="shares the day is split into")
    ap.add_argument("--datadir", required=True, help="root of the day archive")
    ap.add_argument("--out", required=True, help="root of the pick CSVs")
    ap.add_argument("--ckpt", default="redpan_motion",
                    help="shipped name (redpan_motion, edge_rp90, redpan_60s) or a .pt path")
    ap.add_argument("--xml-dir", default=None, help="<NET>.<STA>.xml for amplitudes; omit for none")
    ap.add_argument("--mode", default="single", choices=("single", "sliding"))
    ap.add_argument("--hp-freq", type=float, default=1.0, help="high-pass of the model input (Hz)")
    ap.add_argument("--p-thr", type=float, default=0.30)
    ap.add_argument("--s-thr", type=float, default=0.20)
    ap.add_argument("--det-thr", type=float, default=0.50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true", help="pick again over existing CSVs")
    ap.add_argument("--stations", default="", help="comma-separated stations only (testing)")
    ap.add_argument("--limit", type=int, default=0, help="at most N instruments (testing)")
    a = ap.parse_args(argv)
    if (a.year is None) != (a.julday is None):
        ap.error("give both -y and -j, or neither (yesterday)")
    if a.year is None:
        y = UTCDateTime() - 86400
        a.year, a.julday = y.year, y.julday
    if not 0 <= a.share < a.shares:
        ap.error("-i must be in 0..n-1")
    if a.ckpt == "redpan60_microseismic":
        ap.error("redpan60_microseismic reads 1-2 kHz records at their own rate, and this "
                 "worker resamples to 100 Hz; use scripts/microseismic_inference.py")
    return a


def main(argv=None):
    a = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tag = f"[{a.year:04d}/{a.julday:03d} {a.share}/{a.shares}]"
    day_dir = os.path.join(a.out, f"{a.year:04d}", f"{a.julday:03d}")

    def csv_of(wfid):
        return os.path.join(day_dir, f"picks_{wfid}.csv")

    every = list_instruments(a.datadir, a.year, a.julday)
    if not every:
        log.warning("%s no instruments under %s", tag, a.datadir)
        return 0
    todo = sorted(every)
    if a.stations:
        keep = {s.strip() for s in a.stations.split(",")}
        todo = [w for w in todo if w.split(".")[1] in keep]
    rng = np.random.default_rng(0)                  # mixes stations, so shares take as long
    todo = [todo[k] for k in rng.permutation(len(todo))][a.share::a.shares]
    if not a.overwrite:
        todo = [w for w in todo if not os.path.exists(csv_of(w))]
    if a.limit:
        todo = todo[:a.limit]

    failed = 0
    if todo:
        os.makedirs(day_dir, exist_ok=True)
        log.info("%s %d instruments on %s", tag, len(todo), a.device)
        worker = DayWorker(a)
        for k, wfid in enumerate(todo, 1):
            try:
                n = worker.run(wfid, every[wfid], csv_of(wfid))
                if n is not None:
                    log.info("%s %d/%d %s: %d P-S pairs", tag, k, len(todo), wfid, n)
            except Exception as e:                  # one bad instrument must not stop the day
                failed += 1
                log.warning("%s %d/%d %s: failed (%s: %s)", tag, k, len(todo), wfid,
                            type(e).__name__, e)

    whole_day = not (a.stations or a.limit)
    if whole_day and all(os.path.exists(csv_of(w)) for w in every):
        open(os.path.join(day_dir, ".done"), "w").close()
        log.info("%s day complete", tag)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
