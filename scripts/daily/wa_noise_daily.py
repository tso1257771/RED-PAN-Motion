#!/usr/bin/env python
"""Wood-Anderson amplitudes with their noise for the picks that already exist: one day, no model, no GPU.

Reads the pick CSVs of a day (``redpan_motion.picks.COLUMNS``) and the waveforms of the same day, and measures
every P-S pair with ``redpan_motion.wa_noise.measure_pair``. The pick CSVs are only read. One file per instrument:

    <out>/<YYYY>/<JJJ>/wa_<NET>.<STA>.<LOC>.<CHN2>.csv.gz        one row per pair, redpan_motion.wa_noise.COLUMNS

A row joins the pick table on ``id`` and ``pick_idx`` (``p_time`` and ``s_time`` repeat the two pick times).

Archive layouts (``--layout``):
    cwa      <datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>   (as the daily worker)
    sacday   <datadir>/<YYYY>.<JJJ>/<NET>.<STA>.<CHN>.<LOC>.<YYYY>.<JJJ>.sac   (location -- means none)
``--datadir`` takes several roots separated by commas. The first root that has the instrument is used.

Per instrument: the day is read, and the day before or after as well when a pick lies within 160 s of the start
or 300 s of the end of the day. Each component is merged with gaps interpolated, brought to 100 Hz if needed, and
placed on the grid [00:00 - 150 s, 24:00 + 300 s]. A sample is marked as not recorded when it lies before the
first sample, after the last, in a gap, or in a run of zeros of 1 s or more (a zero-filled archive). Such samples
are filled by interpolation for the filters, are left out of the noise numbers, and are counted in the gap
columns. Each component has its own marks, so a dead vertical does not remove the horizontals.

Every pair of every pick CSV gets a row. When the amplitudes are empty, ``note`` says why: no waveform, no
station file, or failed with the error. Failed instruments are also listed in ``<out>/<YYYY>/<JJJ>/failed.txt``
and the exit code is 1.

The tool stops before it writes anything when a waveform root, the station folder or the pick folder does not
exist, or when no instrument of the day has a waveform (exit code 2), so that an unmounted disk cannot produce a
day of empty files.

Resume: an instrument with a file is skipped. A file is written to a temporary name and then renamed. When every
instrument with a pick CSV has its file, ``<out>/<YYYY>/<JJJ>/.done`` is written. Memory: about 1 GB per worker.

    PYTHONPATH=. python scripts/daily/wa_noise_daily.py --picks outputs/redpan_picks --datadir /data/archive \\
        --xml-dir stationxml/ --out outputs/wa_noise -y 2024 -j 100 --workers 16
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import obspy
import pandas as pd
from obspy import UTCDateTime

from redpan_motion import wa_noise as W

log = logging.getLogger("wa_noise_daily")

FS = 100.0
PRE_SEC, POST_SEC = 150, 300      # the grid: the pick day with room for the cut of a pick at either end
NEED_PREV_SEC, NEED_NEXT_SEC = 160, 300
ZERO_RUN_SEC = 1.0                # a run of zeros this long is a gap of a zero-filled archive
ENZ = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2, "3": 2}
_INV: dict = {}


def list_cwa(datadir: str, year: int, jday: int) -> dict:
    """{"NET.STA.LOC.CHN2": glob} of a CWA day archive."""
    out = {}
    for f in glob.glob(f"{datadir}/*/A/{year:04d}/{jday:03d}/*/*"):
        parts = os.path.basename(f).split(".")
        if len(parts) >= 6 and len(parts[3]) == 3:
            sta, net, loc, chn = parts[:4]
            out.setdefault(f"{net}.{sta}.{loc}.{chn[:2]}",
                           f"{os.path.dirname(f)}/{sta}.{net}.{loc}.{chn[:2]}?.{year:04d}.{jday:03d}")
    return out


def list_sacday(datadir: str, year: int, jday: int) -> dict:
    """{"NET.STA.LOC.CHN2": glob} of a folder of SAC day files."""
    out = {}
    folder = f"{datadir}/{year:04d}.{jday:03d}"
    for f in glob.glob(f"{folder}/*.sac"):
        parts = os.path.basename(f).split(".")
        if len(parts) >= 6 and len(parts[2]) == 3:
            net, sta, chn, loc = parts[:4]
            out.setdefault(f"{net}.{sta}.{'' if loc == '--' else loc}.{chn[:2]}",
                           f"{folder}/{net}.{sta}.{chn[:2]}?.{loc}.{year:04d}.{jday:03d}.sac")
    return out


LAYOUTS = {"cwa": list_cwa, "sacday": list_sacday}


def list_instruments(datadirs: str, layout: str, year: int, jday: int) -> dict:
    out: dict = {}
    for root in datadirs.split(","):
        for wfid, pattern in LAYOUTS[layout](root.strip(), year, jday).items():
            out.setdefault(wfid, pattern)
    return out


def inventory(xml_dir: str, net: str, sta: str):
    if (net, sta) not in _INV:
        xml = os.path.join(xml_dir, f"{net}.{sta}.xml")
        try:
            _INV[(net, sta)] = obspy.read_inventory(xml) if os.path.exists(xml) else None
        except Exception as e:
            log.warning("%s: station file not read (%s)", xml, e)
            _INV[(net, sta)] = None
    return _INV[(net, sta)]


def zero_spans(tr) -> list:
    """(start, end) times of the parts of a trace that are not runs of zeros of ZERO_RUN_SEC or more."""
    zero = np.asarray(tr.data) == 0
    t0, dt, n = tr.stats.starttime, tr.stats.delta, tr.stats.npts
    if not zero.any():
        return [(t0, t0 + (n - 1) * dt)]
    edges = np.diff(np.concatenate([[0], zero.astype(np.int8), [0]]))
    cuts = [(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if (b - a) * dt >= ZERO_RUN_SEC]
    spans, at = [], 0
    for a, b in cuts:
        if a > at:
            spans.append((t0 + at * dt, t0 + (a - 1) * dt))
        at = b
    if at < n:
        spans.append((t0 + at * dt, t0 + (n - 1) * dt))
    return spans


def fill_zero_runs(tr, spans: list) -> None:
    """Replace the samples of a trace outside ``spans`` (its long runs of zeros) by interpolation, in place."""
    n = tr.stats.npts
    good = np.zeros(n, dtype=bool)
    for start, end in spans:
        a = int(round((start - tr.stats.starttime) * tr.stats.sampling_rate))
        b = int(round((end - tr.stats.starttime) * tr.stats.sampling_rate)) + 1
        good[max(0, a):min(n, b)] = True
    if good.all() or not good.any():
        return
    grid = np.arange(n)
    data = np.asarray(tr.data, dtype=np.float64)
    tr.data = np.interp(grid, grid[good], data[good])


def load_day(patterns: list, t0: UTCDateTime, npts: int) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Counts (3, npts) on the grid from ``t0``, rows E N Z, the (3, npts) marks of recorded samples, and the
    sampling rate of the files. None when no component has data on the grid."""
    st = obspy.Stream()
    for pattern in patterns:
        st += obspy.read(pattern)
    st = obspy.Stream([tr for tr in st if tr.stats.npts > 0 and tr.stats.channel[-1].upper() in ENZ])
    count: dict = {}
    for tr in st:                                  # two channel codes on one row: keep the one with more samples
        row = ENZ[tr.stats.channel[-1].upper()]
        count.setdefault(row, {}).setdefault(tr.stats.channel, 0)
        count[row][tr.stats.channel] += tr.stats.npts
    keep = {max(chans, key=chans.get) for chans in count.values()}
    st = obspy.Stream([tr for tr in st if tr.stats.channel in keep])
    if not st:
        return None
    fs_orig = float(max(tr.stats.sampling_rate for tr in st))
    raw = np.zeros((3, npts), dtype=np.float64)
    valid = np.zeros((3, npts), dtype=bool)
    for tr in st:
        tr.data = np.asarray(tr.data, dtype=np.float64)     # one type, or merge refuses mixed files
        spans = zero_spans(tr)
        valid[ENZ[tr.stats.channel[-1].upper()]] |= W.spans_mask(spans, t0, npts, FS)
        fill_zero_runs(tr, spans)                  # before resampling, which would ring at the step to zero
    st.merge(fill_value="interpolate")
    if any(tr.stats.sampling_rate != FS for tr in st):
        st.detrend("demean").detrend("linear").resample(FS)
    grid = np.arange(npts)
    for tr in st:
        row = ENZ[tr.stats.channel[-1].upper()]
        a = int(round((tr.stats.starttime - t0) * FS))
        lo, hi = max(0, a), min(npts, a + tr.stats.npts)
        if hi > lo:
            raw[row, lo:hi] = tr.data[lo - a:hi - a]
        valid[row, :lo] = False
        valid[row, hi:] = False
        if valid[row].any():                       # samples that were not recorded: interpolated, ends held
            raw[row] = np.interp(grid, grid[valid[row]], raw[row][valid[row]])
    if not valid.any():
        return None
    return raw, valid, fs_orig


def read_pairs(csv: str) -> pd.DataFrame:
    """One row per pair of a pick CSV: id, pick_idx, p_time, s_time."""
    pk = pd.read_csv(csv, usecols=["id", "timestamp", "type", "pick_idx"], dtype={"id": str, "timestamp": str})
    if pk.empty:
        return pd.DataFrame(columns=W.KEY_COLUMNS)
    p = pk[pk.type == "p"]
    s = pk[pk.type == "s"]
    if p.pick_idx.duplicated().any() or s.pick_idx.duplicated().any():
        raise ValueError(f"{csv}: a pick_idx is used by more than one pair")
    both = p.set_index("pick_idx").join(s.set_index("pick_idx").timestamp.rename("s_time"), how="inner")
    return both.rename(columns={"timestamp": "p_time"}).reset_index()[W.KEY_COLUMNS]


def write_rows(rows: list, out_file: str) -> None:
    df = pd.DataFrame(rows, columns=W.COLUMNS)
    for c in W.INT_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    tmp = f"{out_file}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False, float_format="%.5g", compression="gzip")
    os.replace(tmp, out_file)


def measure_instrument(job: tuple) -> tuple[str, int, str]:
    """Measure one instrument and write its file. Returns (instrument, pairs, note)."""
    wfid, patterns, csv, out_file, xml_dir, year, jday = job
    pairs = read_pairs(csv)
    rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
    note = ""
    try:
        note = _measure(rows, pairs, wfid, patterns, xml_dir, year, jday)
    except Exception as e:                           # one bad instrument must not stop the day
        note = f"failed ({type(e).__name__}: {e})"[:200].replace(",", " ").replace("\n", " ")
        rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
    for row in rows:
        if note and not (np.isfinite(row["WA0_E_pk"]) or np.isfinite(row["WA0_N_pk"])):
            row["note"] = note
    write_rows(rows, out_file)
    return wfid, len(rows), note


def _measure(rows: list, pairs: pd.DataFrame, wfid: str, patterns: list, xml_dir: str, year: int, jday: int) -> str:
    """Fill the rows of one instrument. Returns the note for rows that stay empty."""
    if not len(pairs):
        return ""
    if not patterns[1]:
        return "no waveform"
    net, sta, loc, chn2 = wfid.split(".")
    inv = inventory(xml_dir, net, sta)
    if inv is None:
        return "no station file"
    day = UTCDateTime(year=year, julday=jday)
    t0 = day - PRE_SEC
    npts = int(round((86400 + PRE_SEC + POST_SEC) * FS))
    p_idx = np.array([int(round((UTCDateTime(t) - t0) * FS)) for t in pairs.p_time])
    s_idx = np.array([int(round((UTCDateTime(t) - t0) * FS)) for t in pairs.s_time])
    use = [patterns[1]]
    if patterns[0] and p_idx.min() < (PRE_SEC + NEED_PREV_SEC) * FS:
        use.insert(0, patterns[0])
    if patterns[2] and s_idx.max() > (PRE_SEC + 86400 - NEED_NEXT_SEC) * FS:
        use.append(patterns[2])
    loaded = load_day(use, t0, npts)
    if loaded is None:
        return "no waveform"
    raw, valid, fs_orig = loaded
    order = np.sort(np.unique(p_idx))
    for k in range(len(pairs)):
        at = int(np.searchsorted(order, p_idx[k]))
        prev_p = int(order[at - 1]) if at > 0 else None
        next_p = int(order[at + 1]) if at + 1 < len(order) else None
        rows[k].update(W.measure_pair(raw, int(p_idx[k]), int(s_idx[k]), inv, net, sta, loc, chn2, t0,
                                      prev_p_idx=prev_p, next_p_idx=next_p, valid=valid))
        rows[k]["fs_orig"] = fs_orig
    return "no data in the window or no response"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wood-Anderson amplitudes with noise for existing picks (one day)")
    ap.add_argument("-y", "--year", type=int, required=True)
    ap.add_argument("-j", "--julday", type=int, required=True)
    ap.add_argument("--picks", required=True, help="root of the pick CSVs: <picks>/<YYYY>/<JJJ>/picks_<id>.csv")
    ap.add_argument("--datadir", required=True, help="root of the waveforms, or several separated by commas")
    ap.add_argument("--layout", default="cwa", choices=sorted(LAYOUTS))
    ap.add_argument("--xml-dir", required=True, help="<NET>.<STA>.xml station files")
    ap.add_argument("--out", required=True, help="root of the output files")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stations", default="", help="comma-separated stations only (testing)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tag = f"[{a.year:04d}/{a.julday:03d}]"
    for folder in a.datadir.split(",") + [a.xml_dir, a.picks]:
        if not os.path.isdir(folder.strip()):
            log.error("%s folder not found: %s; nothing written", tag, folder)
            return 2
    pick_dir = os.path.join(a.picks, f"{a.year:04d}", f"{a.julday:03d}")
    day_dir = os.path.join(a.out, f"{a.year:04d}", f"{a.julday:03d}")
    csvs = {os.path.basename(f)[len("picks_"):-len(".csv")]: f for f in sorted(glob.glob(f"{pick_dir}/picks_*.csv"))}
    if not csvs:
        log.warning("%s no pick CSVs under %s", tag, pick_dir)
        return 0
    day = UTCDateTime(year=a.year, julday=a.julday)
    days = [day - 86400, day, day + 86400]
    lists = [list_instruments(a.datadir, a.layout, d.year, d.julday) for d in days]
    if not any(w in lists[1] for w in csvs):
        log.error("%s no instrument of the day has a waveform under %s; nothing written", tag, a.datadir)
        return 2

    def out_of(wfid: str) -> str:
        return os.path.join(day_dir, f"wa_{wfid}.csv.gz")

    todo = sorted(csvs)
    if a.stations:
        keep = {s.strip() for s in a.stations.split(",")}
        todo = [w for w in todo if w.split(".")[1] in keep]
    if not a.overwrite:
        todo = [w for w in todo if not os.path.exists(out_of(w))]
    os.makedirs(day_dir, exist_ok=True)
    jobs = [(w, [x.get(w) for x in lists], csvs[w], out_of(w), a.xml_dir, a.year, a.julday) for w in todo]
    log.info("%s %d instruments, %d with waveforms", tag, len(jobs), sum(j[1][1] is not None for j in jobs))
    pairs, notes, failed = 0, {}, []
    def results():
        if a.workers <= 1:                           # no pool: one process, in order
            yield from map(measure_instrument, jobs)
            return
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for done in as_completed([pool.submit(measure_instrument, job) for job in jobs]):
                yield done.result()

    try:
        for wfid, n, note in results():
            pairs += n
            key = "failed" if note.startswith("failed") else note
            if key and key != "no data in the window or no response":
                notes[key] = notes.get(key, 0) + 1
            if key == "failed":
                failed.append(f"{wfid} {note}")
                log.warning("%s %s: %s", tag, wfid, note)
    except BrokenProcessPool:
        log.error("%s a worker process was killed (memory?); run the day again with fewer workers", tag)
        return 1
    log.info("%s %d pairs written; %s", tag, pairs, notes or "all instruments measured")
    if failed:
        with open(os.path.join(day_dir, "failed.txt"), "a") as f:
            f.write("\n".join(failed) + "\n")
    if not a.stations and all(os.path.exists(out_of(w)) for w in csvs):
        open(os.path.join(day_dir, ".done"), "w").close()
        log.info("%s day complete", tag)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
