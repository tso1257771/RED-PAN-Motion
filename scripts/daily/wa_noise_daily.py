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

Per instrument: the day is read, and the last minutes of the day before or the first minutes of the day after as
well when a pick lies within 160 s of the start or 300 s of the end of the day. Every file is cut to its own day
first, so two day files that overlap (files that run past midnight) cannot disagree. Each component is merged with
gaps interpolated, brought to 100 Hz if needed, and placed on the grid [00:00 - 150 s, 24:00 + 300 s]. A sample is
marked as not recorded when it lies before the first sample, after the last, in a gap, where two pieces of a file
overlap, or in a run of one unchanged value (a zero-filled archive or a stuck digitizer). The run must last 1 s,
or longer for a record so coarse that honest equal samples are common (``flat_spans``). Files not at 100 Hz are
resampled in the frequency domain without a window (the picking worker used a Hann window, which lowers a 10 Hz
amplitude of a 50 Hz file by a third: for such files the legacy amplitude is lower than this one). Such
samples are filled by interpolation for the filters, are left out of the noise numbers, and are counted in the gap
columns. Each component has its own marks, so a dead vertical does not remove the horizontals.

Every pair of every pick CSV gets a row. When the amplitudes are empty, ``note`` says why: no waveform, no
station file, no data in the window or no response, or failed with the error.

What stops a day, so that a broken setup cannot produce a day that looks finished:
  exit 2, nothing written   a waveform root, the station folder or the pick folder does not exist; no instrument
                            of the day has a waveform; no instrument with a waveform has a station file
  exit 1, no .done          more than ``--max-missing`` (0.05) of the instruments with pairs have no waveform
                            file (a network folder that is not mounted). Their files are not written, so the
                            next run tries again. Below the limit their rows say ``no waveform``.
  exit 1, no .done          a waveform file or a pick CSV could not be read (a dropped mount, a damaged file): the
                            instrument gets no file and is tried again by the next run. It is listed in
                            <out>/<YYYY>/<JJJ>/failed.txt. ``--keep-failed`` writes its rows with the reason
                            instead, for a file that is damaged for good, and lets the day finish.
  exit 0, .done             an instrument whose data make the measurement fail in the same way on every run
                            has its rows with ``failed (...)`` and is listed in failed.txt
  exit 1, no .done          a worker process was killed (memory): run the day again with fewer workers

Resume: an instrument with a file is skipped. A file is written to a temporary name and then renamed. When every
instrument with a pick CSV has its file, ``<out>/<YYYY>/<JJJ>/.done`` is written, and ``run_info.txt`` in the same
folder records the command and the versions. Memory: up to 2 GB per worker.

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
import scipy
from obspy import UTCDateTime

from redpan_motion import wa_noise as W

log = logging.getLogger("wa_noise_daily")


class ReadError(Exception):
    """A file could not be read. The instrument is tried again by the next run."""

FS = 100.0
PRE_SEC, POST_SEC = 150, 300      # the grid: the pick day with room for the cut of a pick at either end
NEED_PREV_SEC, NEED_NEXT_SEC = 160, 300
FLAT_RUN_SEC = 1.0                # a run of one unchanged value this long was not recorded
FLAT_RUN_MAX_SEC = 120.0          # the longest run asked of a coarse record
ENZ = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2, "3": 2}
_INV: dict = {}


def list_cwa(datadir: str, year: int, jday: int) -> dict:
    """{"NET.STA.LOC.CHN2": glob} of a CWA day archive."""
    out = {}
    for f in sorted(glob.glob(f"{datadir}/*/A/{year:04d}/{jday:03d}/*/*")):
        parts = os.path.basename(f).split(".")
        if len(parts) >= 6 and len(parts[3]) == 3:
            sta, net, loc, chn = parts[:4]         # an instrument under two folders: the last one, as the worker
            out[f"{net}.{sta}.{loc}.{chn[:2]}"] = (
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


def flat_run_length(same: np.ndarray, fs: float) -> int:
    """Samples a run of one value must last to count as not recorded.

    FLAT_RUN_SEC for an ordinary record. In a coarse record (noise of a fraction of a count) equal neighbours are
    common, so the length is raised until fewer than 0.001 honest runs are expected in the file: with p the
    share of equal neighbours in the file and n its length, ln(0.001 / n) / ln(p) samples, at most
    FLAT_RUN_MAX_SEC. A file that is mostly a dead stretch also has a high p: there only the long dead
    stretches are marked, and a short one passes as a flat record.
    """
    base = max(2, int(round(FLAT_RUN_SEC * fs)))
    n = len(same)
    equal = int(np.count_nonzero(same))
    if n < base or equal == 0:
        return base
    p = min(equal / n, 0.9999)
    need = int(np.ceil(np.log(0.001 / n) / np.log(p)))
    return int(min(max(base, need), round(FLAT_RUN_MAX_SEC * fs)))


def flat_spans(tr) -> list:
    """(start, end) times of the parts of a trace that are not long runs of one value (``flat_run_length``)."""
    data = np.asarray(tr.data)
    t0, dt, n = tr.stats.starttime, tr.stats.delta, tr.stats.npts
    if n < 2:
        return [(t0, t0 + (n - 1) * dt)]
    equal = np.diff(data) == 0
    need = flat_run_length(equal, tr.stats.sampling_rate)
    if n < need:
        return [(t0, t0 + (n - 1) * dt)]
    same = np.concatenate([[0], equal.astype(np.int8), [0]])
    edges = np.diff(same)
    cuts = [(a, b + 1) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b + 1 - a >= need]
    spans, at = [], 0
    for a, b in cuts:
        if a > at:
            spans.append((t0 + at * dt, t0 + (a - 1) * dt))
        at = b
    if at < n:
        spans.append((t0 + at * dt, t0 + (n - 1) * dt))
    return spans


def fill_outside(tr, spans: list) -> None:
    """Replace the samples of a trace outside ``spans`` by interpolation, in place (before resampling, which
    would ring at a step)."""
    n = tr.stats.npts
    good = np.zeros(n, dtype=bool)
    for start, end in spans:
        a = int(round((start - tr.stats.starttime) * tr.stats.sampling_rate))
        b = int(round((end - tr.stats.starttime) * tr.stats.sampling_rate)) + 1
        good[max(0, a):min(n, b)] = True
    if good.all() or not good.any():
        return
    grid = np.arange(n)
    tr.data = np.interp(grid, grid[good], tr.data[good])


def read_own_day(pattern: str, day: UTCDateTime, lo: UTCDateTime | None = None,
                 hi: UTCDateTime | None = None) -> obspy.Stream:
    """The seismometer traces of the files of one day, cut to that day (and to [lo, hi] when given)."""
    st = obspy.read(pattern) if lo is None else obspy.read(pattern, starttime=lo, endtime=hi)
    out = obspy.Stream()
    for tr in st:
        if tr.stats.channel[-1].upper() not in ENZ or tr.stats.npts == 0:
            continue
        half = 0.5 * tr.stats.delta                # the day owns the samples nearest to its own grid
        start, end = day - half, day + 86400 - half - 1e-6
        tr.trim(max(start, lo) if lo else start, min(end, hi) if hi else end, nearest_sample=False)
        if tr.stats.npts > 0:
            tr.data = np.asarray(tr.data, dtype=np.float64)     # one type, or merge refuses mixed files
            out.append(tr)
    return out


def load_day(patterns: list, day: UTCDateTime, t0: UTCDateTime, npts: int, need_prev: bool,
             need_next: bool) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Counts (3, npts) on the grid from ``t0``, rows E N Z, the (3, npts) marks of recorded samples, and the
    sampling rate of the files. None when no component has data on the grid.

    patterns: globs of the day before, the day and the day after (None when there is no file).
    """
    try:
        st = read_own_day(patterns[1], day)
    except Exception as e:
        raise ReadError(f"{type(e).__name__}: {e}") from e
    count: dict = {}
    for tr in st:                                  # two channel codes on one row: keep the one with more samples
        row = ENZ[tr.stats.channel[-1].upper()]
        count.setdefault(row, {}).setdefault(tr.stats.channel, 0)
        count[row][tr.stats.channel] += tr.stats.npts
    keep = {max(chans, key=chans.get) for chans in count.values()}
    st = obspy.Stream([tr for tr in st if tr.stats.channel in keep])
    if not st:
        return None
    rate = {tr.stats.channel: tr.stats.sampling_rate for tr in st}
    codes = (st[0].stats.network, st[0].stats.station, st[0].stats.location)
    for tr in st:
        tr.stats.network, tr.stats.station, tr.stats.location = codes
    end = t0 + npts / FS
    for want, pattern, other, lo, hi in ((need_prev, patterns[0], day - 86400, t0, day),
                                         (need_next, patterns[2], day + 86400, day + 86400, end)):
        if not (want and pattern):
            continue
        try:                                       # a neighbour that cannot be used costs only the day's ends
            for tr in read_own_day(pattern, other, lo, hi):
                if rate.get(tr.stats.channel) == tr.stats.sampling_rate:
                    tr.stats.network, tr.stats.station, tr.stats.location = codes    # one id, so they merge
                    st.append(tr)
        except Exception as e:
            log.warning("%s: not used (%s: %s)", pattern, type(e).__name__, e)
    fs_orig = float(max(rate.values()))
    raw = np.zeros((3, npts), dtype=np.float64)
    valid = np.zeros((3, npts), dtype=bool)
    overlap = np.zeros((3, npts), dtype=bool)

    def mark(mask_row: np.ndarray, start: UTCDateTime, end: UTCDateTime) -> None:
        a = max(0, int(round((start - t0) * FS)))
        b = min(npts, int(round((end - t0) * FS)) + 1)
        if b > a:
            mask_row[a:b] = True

    last_end: dict = {}
    for tr in sorted(st, key=lambda x: (x.stats.channel, x.stats.starttime)):
        row = ENZ[tr.stats.channel[-1].upper()]
        prev_end = last_end.get(tr.stats.channel)
        if prev_end is not None and tr.stats.starttime <= prev_end:      # two pieces of one file overlap
            mark(overlap[row], tr.stats.starttime, min(prev_end, tr.stats.endtime))
            tr.trim(prev_end + 0.5 * tr.stats.delta, nearest_sample=False)
            if tr.stats.npts == 0:
                continue
        last_end[tr.stats.channel] = max(tr.stats.endtime, prev_end) if prev_end is not None else tr.stats.endtime
        spans = flat_spans(tr)
        for start, end in spans:
            mark(valid[row], start, end)
        fill_outside(tr, spans)
    valid &= ~overlap
    st = obspy.Stream([tr for tr in st if tr.stats.npts > 0])
    st.merge(fill_value="interpolate")
    if any(tr.stats.sampling_rate != FS for tr in st):
        st.detrend("linear").resample(FS, window=None)     # no window: a Hann window lowers the high frequencies
    grid = np.arange(npts)
    covered = np.zeros((3, npts), dtype=bool)
    for tr in st:
        row = ENZ[tr.stats.channel[-1].upper()]
        a = int(round((tr.stats.starttime - t0) * FS))
        lo, hi = max(0, a), min(npts, a + tr.stats.npts)
        if hi > lo:
            raw[row, lo:hi] = tr.data[lo - a:hi - a]
            covered[row, lo:hi] = True
    valid &= covered
    for row in range(3):
        if valid[row].any():                       # samples that were not recorded: interpolated, ends held
            raw[row] = np.interp(grid, grid[valid[row]], raw[row][valid[row]])
    if not valid.any():
        return None
    return raw, valid, fs_orig


def has_picks(csv: str) -> bool:
    """True when a pick CSV has a line after its header."""
    try:
        with open(csv) as f:
            return bool(f.readline()) and bool(f.readline().strip())
    except OSError:
        return True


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
    """Measure one instrument and write its file. Returns (instrument, pairs, note). After a read error no file
    is written unless ``keep_failed``."""
    wfid, patterns, csv, out_file, xml_dir, year, jday, keep_failed = job
    try:
        pairs = read_pairs(csv)
    except Exception as e:
        if keep_failed:
            write_rows([], out_file)
        return wfid, 0, f"read error (pick CSV: {type(e).__name__}: {e})"[:200]
    rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
    note = ""
    try:
        note = _measure(rows, pairs, wfid, patterns, xml_dir, year, jday)
    except ReadError as e:
        note = f"read error ({e})"[:200].replace(",", " ").replace("\n", " ")
        if not keep_failed:
            return wfid, 0, note
        rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
    except Exception as e:                           # a fault of the data: the same on every run
        note = f"failed ({type(e).__name__}: {e})"[:200].replace(",", " ").replace("\n", " ")
        rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
    for row in rows:
        if note and not any(np.isfinite(row[f"WA0_{c}_pk"]) for c in W.COMPONENTS):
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
    loaded = load_day(patterns, day, t0, npts, need_prev=bool(p_idx.min() < (PRE_SEC + NEED_PREV_SEC) * FS),
                      need_next=bool(s_idx.max() > (PRE_SEC + 86400 - NEED_NEXT_SEC) * FS))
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
    ap.add_argument("--max-missing", type=float, default=0.05,
                    help="largest share of the instruments with pairs that may lack a waveform file (1: any)")
    ap.add_argument("--keep-failed", action="store_true",
                    help="write the rows of an instrument whose files cannot be read, with the reason")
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
    with_wave = [w for w in csvs if w in lists[1]]
    if not any(os.path.exists(os.path.join(a.xml_dir, ".".join(w.split(".")[:2]) + ".xml")) for w in with_wave):
        log.error("%s no <NET>.<STA>.xml in %s for any instrument of the day; nothing written", tag, a.xml_dir)
        return 2
    os.makedirs(day_dir, exist_ok=True)
    held = []
    if a.max_missing < 1:                              # a pick CSV with pairs came from a waveform file
        with_pairs = [w for w in csvs if has_picks(csvs[w])]
        missing = [w for w in with_pairs if w not in lists[1]]
        share = len(missing) / max(1, len(with_pairs))
        if share > a.max_missing:
            held = sorted(set(missing) & set(todo))
            todo = [w for w in todo if w not in set(missing)]
            log.error("%s %d of %d instruments with pairs have no waveform file (%.1f %%, limit %.1f %%): their "
                      "files are not written. First: %s", tag, len(missing), len(with_pairs), 100 * share,
                      100 * a.max_missing, missing[:5])
    jobs = [(w, [x.get(w) for x in lists], csvs[w], out_of(w), a.xml_dir, a.year, a.julday, a.keep_failed)
            for w in todo]
    log.info("%s %d instruments, %d with waveforms", tag, len(jobs), sum(j[1][1] is not None for j in jobs))
    pairs, notes, failed, unread = 0, {}, [], len(held)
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
            key = note.split(" (")[0] if note.startswith(("failed", "read error")) else note
            if key and key != "no data in the window or no response":
                notes[key] = notes.get(key, 0) + 1
            if key in ("failed", "read error"):
                failed.append(f"{wfid} {note}")
                unread += key == "read error" and not a.keep_failed
                log.warning("%s %s: %s", tag, wfid, note)
    except BrokenProcessPool:
        log.error("%s a worker process was killed (memory?); run the day again with fewer workers", tag)
        return 1
    log.info("%s %d pairs written; %s", tag, pairs, notes or "all instruments measured")
    failed += [f"{w} no waveform file (over --max-missing)" for w in held]
    if failed:
        with open(os.path.join(day_dir, "failed.txt"), "a") as f:
            f.write("\n".join(failed) + "\n")
    with open(os.path.join(day_dir, "run_info.txt"), "a") as f:
        f.write(f"{UTCDateTime()} {W.WA_NOISE_VERSION} numpy-{np.__version__} scipy-{scipy.__version__} "
                f"pandas-{pd.__version__} python-{sys.version.split()[0]} instruments={len(jobs)} pairs={pairs} "
                f"args={' '.join(sys.argv[1:] if argv is None else argv)}\n")
    if not a.stations and all(os.path.exists(out_of(w)) for w in csvs):
        open(os.path.join(day_dir, ".done"), "w").close()
        log.info("%s day complete", tag)
    return 1 if unread else 0


if __name__ == "__main__":
    sys.exit(main())
