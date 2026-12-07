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
overlap and differ, in a run of one unchanged value (a zero-filled archive or a stuck digitizer), or when it is
a zero between samples that lie far from zero on one side (a dropout filled with zeros, also of one sample:
``zero_dropouts``). The run must
last 1 s. Only where the record is coarse (it repeats its value in more than half of the samples of the hour
around the run) a run that the record enters or leaves by a single step is data, up to 120 s
(``not_recorded``). The pieces of a channel are judged together. Files not at 100 Hz are resampled with a polyphase filter after their level
is taken off (the picking worker resampled the whole day in the frequency domain with a Hann window, which
lowers a 10 Hz amplitude of a 50 Hz file by a third: for such files the legacy amplitude is lower than this
one). Samples that were not recorded are filled by interpolation before any filter, are left out of the noise
numbers, and are counted in the gap columns. Each component has its own marks, so a dead vertical does not
remove the horizontals. When a channel has pieces at two sampling rates, the rate with more samples is used.

Every pair of every pick CSV gets a row. When the amplitudes are empty, ``note`` says why: no waveform, no
station file, no data in the window, no response, not measured (the pick itself), failed with the error, or
the trouble of the instrument (read error ...).

What stops a day, so that a broken setup cannot produce a day that looks finished:
  exit 2, nothing written   a waveform root, the station folder or the pick folder does not exist; no instrument
                            of the day has a waveform; no instrument with a waveform has a station file
  exit 1, no .done          more than ``--max-missing`` (0.05) of the instruments with pairs have no waveform
                            file (a network folder that is not mounted). Their files are not written, so the
                            next run tries again. Below the limit their rows say ``no waveform``.
  exit 1, nothing written   a folder of the archive or the pick folder of the day exists and could not be listed
  exit 3, no .done          a few instruments are in trouble: a waveform file (also of a neighbour day that is
                            needed), a station file or a pick CSV gave an error, memory ran out, the
                            measurement failed, or many of the pairs of an instrument had no data (a file cut
                            short) or failed. Each gets no file and is tried again by the next run. It is
                            listed in <out>/<YYYY>/<JJJ>/failed.txt. ``--keep-failed`` writes its rows instead
                            (what could be measured, the rest with the reason), for a file that is damaged for
                            good, and lets the day finish.
  exit 1, no .done          the same for more than 0.05 of the instruments (and more than two), also with
                            ``--keep-failed``: so many are a fault of the day, and no row of them is kept
  exit 1, no .done          a worker process was killed (memory): run the day again with fewer workers

Resume: an instrument with a file that is not empty is skipped. A file is written to a temporary name, flushed
to the disk and then renamed. With ``--keep-failed`` the file of a troubled instrument first has ``.unsure``
added to its name, and gets its name only when the day has counted all of them (a run that is killed before
leaves none). When every instrument with a pick CSV has its file, ``<out>/<YYYY>/<JJJ>/.done`` is written, and
``run_info.txt`` in the same folder records the command and the versions. ``--overwrite`` removes ``.done``
first. Memory: up to 2 GB per worker.

    PYTHONPATH=. python scripts/daily/wa_noise_daily.py --picks outputs/redpan_picks --datadir /data/archive \\
        --xml-dir stationxml/ --out outputs/wa_noise -y 2024 -j 100 --workers 16
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import signal
import sys
import warnings
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import obspy
import pandas as pd
import scipy
from obspy import UTCDateTime
from scipy.signal import resample_poly

from redpan_motion import wa_noise as W

log = logging.getLogger("wa_noise_daily")


class ReadError(Exception):
    """A file could not be read. The instrument is tried again by the next run."""

FS = 100.0
PRE_SEC, POST_SEC = 150, 300      # the grid: the pick day with room for the cut of a pick at either end
NEED_PREV_SEC, NEED_NEXT_SEC = 160, 300
FLAT_RUN_SEC = 1.0                # a run of one unchanged value this long was not recorded
FLAT_RUN_MAX_SEC = 120.0          # the run asked of a coarse record
COARSE_NEAR_SEC = 1800.0          # the record on each side of a run that says whether it is coarse there
ZERO_JUMP = 4.0                   # a zero is a dropout when its neighbours are this many usual changes from zero
ZERO_NEAR = 50                    # samples on each side that give the usual change
MAX_UNREAD_SHARE = 0.05           # more instruments in trouble than this: the day itself failed (exit 1)
CUT_SHORT = ("end of file", "truncated", "incomplete", "not enough to constitute")    # warnings of a reader
                                  # that mean the file was cut short
EMPTY_PAIRS_MIN, EMPTY_PAIRS_SHARE = 3, 0.2    # so many pairs without data: read the instrument again
MAX_RATE_ERROR = 1e-6             # a sampling rate further from a ratio of small whole numbers to 100 Hz is refused
UNSURE = ".unsure"                # added to the name of a file of a troubled instrument until the day accepts it
DAILY_VERSION = "wa_noise_daily_4"
ENZ = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2, "3": 2}
_INV: dict = {}


def names_in(folder: str) -> list:
    """Sorted names in a folder, [] when it does not exist. A folder that exists and cannot be listed is a read
    error (``glob`` would leave it out without a word, and its instruments would pass for absent)."""
    try:
        return sorted(os.listdir(folder))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as e:
        raise ReadError(f"{folder}: {type(e).__name__}: {e}") from e


def list_cwa(datadir: str, year: int, jday: int) -> dict:
    """{"NET.STA.LOC.CHN2": glob} of a CWA day archive."""
    out = {}
    for netdir in names_in(datadir):
        day_dir = f"{datadir}/{netdir}/A/{year:04d}/{jday:03d}"
        for sta_dir in names_in(day_dir):
            for name in names_in(f"{day_dir}/{sta_dir}"):
                parts = name.split(".")
                if len(parts) >= 6 and len(parts[3]) == 3:
                    sta, net, loc, chn = parts[:4]     # an instrument under two folders: the last one, as the worker
                    out[f"{net}.{sta}.{loc}.{chn[:2]}"] = (
                        f"{day_dir}/{sta_dir}/{sta}.{net}.{loc}.{chn[:2]}?.{year:04d}.{jday:03d}")
    return out


def list_sacday(datadir: str, year: int, jday: int) -> dict:
    """{"NET.STA.LOC.CHN2": glob} of a folder of SAC day files."""
    out = {}
    folder = f"{datadir}/{year:04d}.{jday:03d}"
    for name in names_in(folder):
        parts = name.split(".")
        if name.endswith(".sac") and len(parts) >= 6 and len(parts[2]) == 3:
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
        if not os.path.exists(xml):
            _INV[(net, sta)] = None
        else:
            try:
                _INV[(net, sta)] = obspy.read_inventory(xml)
            except Exception as e:                 # not kept: the next run reads it again
                raise ReadError(f"station file {xml}: {type(e).__name__}: {e}") from e
    return _INV[(net, sta)]


def long_runs(equal: np.ndarray, need: int) -> list:
    """(first, last) sample of every run of one value that lasts ``need`` samples. equal[k]: sample k + 1 equals
    sample k."""
    edges = np.diff(np.concatenate([[0], equal.astype(np.int8), [0]]))
    return [(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b + 1 - a >= need]


def flat_rule(pieces: list, fs: float) -> float:
    """The step of the digitizer of one channel: the smallest change between two neighbouring samples of its
    pieces (1 for counts, 0 when the channel never changes)."""
    step = 0.0
    for x in pieces:
        d = np.abs(np.diff(x))
        d = d[d > 0]
        if len(d):
            step = float(d.min()) if step == 0.0 else min(step, float(d.min()))
    return step


def coarse_near(data: np.ndarray, fs: float):
    """A function (first, last sample of a run) -> True when the record is coarse around that run: it repeats
    its value from one sample to the next in more than half of the samples within COARSE_NEAR_SEC of the run
    (the run itself and runs of FLAT_RUN_MAX_SEC left out). Its noise is then a fraction of the step of the
    digitizer, and only such a record can sit on one value for a second while it records. Asked near the run
    and not of the whole day, because a station can be quiet at night and noisy by day."""
    equal = np.diff(data) == 0
    count = np.ones(len(equal), dtype=bool)
    for a, b in long_runs(equal, max(2, int(round(FLAT_RUN_MAX_SEC * fs)))):
        count[a:b] = False
    same = np.concatenate([[0], np.cumsum(equal & count)])
    total = np.concatenate([[0], np.cumsum(count)])
    reach = int(round(COARSE_NEAR_SEC * fs))

    def coarse(a: int, b: int) -> bool:
        lo, hi = max(0, a - reach), min(len(equal), b + reach)
        n = (total[hi] - total[lo]) - (total[b] - total[a])
        return n > 0 and (same[hi] - same[lo]) - (same[b] - same[a]) > 0.5 * n

    return coarse


def zero_dropouts(data: np.ndarray, step: float) -> np.ndarray:
    """Marks of the zeros that an archive put in the place of samples that were not recorded.

    A zero, or a run of zeros, is a dropout when the samples next to it on both sides lie on the same side of
    zero and further from it than ZERO_JUMP times the usual change from one sample to the next there (the
    median over ZERO_NEAR samples on each side). At a level of 18,000 counts a dropout of one sample would
    read as a pulse of 18,000 counts. A record that passes through zero does it between samples of opposite
    sign or in small steps, so its zeros stay. Zeros at the start or the end of a piece have one neighbour,
    and that one is asked alone.
    """
    n = len(data)
    bad = np.zeros(n, dtype=bool)
    zero = data == 0
    if not zero.any() or zero.all():
        return bad
    edges = np.diff(np.concatenate([[0], zero.astype(np.int8), [0]]))
    first, after = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)     # zeros at first .. after - 1
    has_left, has_right = first > 0, after < n
    left = np.abs(np.where(has_left, data[np.maximum(first - 1, 0)], 0.0))
    right = np.abs(np.where(has_right, data[np.minimum(after, n - 1)], 0.0))
    both = has_left & has_right
    level = np.where(both, np.minimum(left, right), np.maximum(left, right))
    one_side = ~both | (data[np.maximum(first - 1, 0)] * data[np.minimum(after, n - 1)] > 0)
    floor = ZERO_JUMP * max(step, 0.0)
    maybe = np.flatnonzero(one_side & (level > floor))
    for a, b, far in zip(first[maybe], after[maybe], level[maybe]):
        near = np.concatenate([np.diff(data[max(0, a - 1 - ZERO_NEAR):a]), np.diff(data[b:b + 1 + ZERO_NEAR])])
        if len(near) and far > ZERO_JUMP * max(float(np.median(np.abs(near))), step):
            bad[a:b] = True
    return bad


def not_recorded(data: np.ndarray, fs: float, step: float | None = None) -> np.ndarray:
    """Marks of the samples of a piece that were not recorded. ``step``: ``flat_rule`` of the channel (None: of
    this piece alone).

    A run of one unchanged value that lasts FLAT_RUN_SEC was not recorded (a zero-filled archive, a stuck
    digitizer), unless the record is coarse there (``coarse_near``) and enters or leaves the run by a single step of the
    digitizer. That is how a coarse record behaves (noise of a fraction of a count, a level that drifts slowly
    from one count to the next). A dead stretch of an ordinary record begins and ends with a jump, and when one
    of its ends happens to lie a count away the record around it is still not coarse. A run of FLAT_RUN_MAX_SEC was not
    recorded in any case. Zeros that stand out from their neighbours are marked as well (``zero_dropouts``).
    """
    n = len(data)
    bad = np.zeros(n, dtype=bool)
    if n < 2:
        return bad
    if step is None:
        step = flat_rule([data], fs)
    coarse = coarse_near(data, fs)
    d = np.abs(np.diff(data))
    longest = int(round(FLAT_RUN_MAX_SEC * fs))
    for a, b in long_runs(d == 0, max(2, int(round(FLAT_RUN_SEC * fs)))):
        bounds = [d[k] for k in (a - 1, b) if 0 <= k < len(d)]
        if b + 1 - a >= longest or not bounds or min(bounds) > 1.5 * step or not coarse(a, b):
            bad[a:b + 1] = True
    return bad | zero_dropouts(data, step)


def flat_spans(tr, step: float | None = None) -> list:
    """(start, end) times of the recorded parts of a trace (``not_recorded``)."""
    t0, dt = tr.stats.starttime, tr.stats.delta
    bad = not_recorded(np.asarray(tr.data), tr.stats.sampling_rate, step)
    edges = np.diff(np.concatenate([[0], (~bad).astype(np.int8), [0]]))
    return [(t0 + a * dt, t0 + (b - 1) * dt) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def to_grid_rate(tr) -> int:
    """Bring a trace to FS in place, in counts. Returns the number of samples at each end of the result that
    depend on the padding (the reach of the filter): ``load_day`` marks them as not recorded.

    A polyphase filter: it acts within a fraction of a second, so the result does not depend on the length of
    the record and a step of the level far away does not reach a sample (a resampling of the whole day in the
    frequency domain does both). The level is taken off first and put back, so the small ripple of the filter's
    gain acts on the signal and not on the offset of the sensor. The ends are padded along a line."""
    rate = float(tr.stats.sampling_rate)
    ratio = Fraction(FS / rate).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    if abs(up / down * rate / FS - 1.0) > MAX_RATE_ERROR:
        raise ValueError(f"sampling rate {rate!r} cannot be brought to {FS:g} Hz")
    if up == down:
        tr.stats.sampling_rate = FS
        return 0
    data = np.asarray(tr.data, dtype=np.float64)
    level = float(np.median(data))
    tr.data = resample_poly(data - level, up, down, padtype="line") + level
    tr.stats.sampling_rate = FS
    return int(np.ceil(10 * max(up, down) / down)) + 1


def fill_spans(tr, spans: list, inside: bool) -> None:
    """Replace by interpolation, in place, the samples of a trace inside ``spans`` (``inside``) or outside them
    (before merging and resampling, which would ring at a step or a wrong sample)."""
    n = tr.stats.npts
    hit = np.zeros(n, dtype=bool)
    for start, end in spans:
        a = int(round((start - tr.stats.starttime) * tr.stats.sampling_rate))
        b = int(round((end - tr.stats.starttime) * tr.stats.sampling_rate)) + 1
        hit[max(0, a):min(n, b)] = True
    good = ~hit if inside else hit
    if good.all() or not good.any():
        return
    grid = np.arange(n)
    tr.data = np.interp(grid, grid[good], np.asarray(tr.data, dtype=np.float64)[good])


def fill_outside(tr, spans: list) -> None:
    fill_spans(tr, spans, inside=False)


def _flat(text) -> str:
    """One line without commas, for a note or failed.txt."""
    return " ".join(str(text).replace(",", " ").split())


def odd_size(f: str) -> str:
    """The reason when a miniSEED file is not a whole number of records (it was cut inside a record: the reader
    drops the rest, often without a word). '' otherwise, and for other formats."""
    try:
        from obspy.io.mseed.core import _is_mseed
        from obspy.io.mseed.util import get_record_information
        if not _is_mseed(f):
            return ""
        extra = int(get_record_information(f).get("excess_bytes", 0))
    except Exception:
        return ""
    return f"{extra} bytes after the last whole record" if extra else ""


def read_files(pattern: str, lo: UTCDateTime | None, hi: UTCDateTime | None, problems: list | None) -> obspy.Stream:
    """All files of a glob, read one by one. A file that cannot be read, or that its reader reports as cut
    short, is a read error when ``problems`` is None. Otherwise the reason is added to ``problems``, and the
    other files and what was read of a file cut short are used."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise ReadError(f"no file matches {os.path.basename(pattern)}")
    st = obspy.Stream()
    for f in files:
        part, text = None, ""
        try:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                part = obspy.read(f) if lo is None else obspy.read(f, starttime=lo - 1, endtime=hi + 1)
            cut = [str(w.message) for w in seen if any(k in str(w.message).lower() for k in CUT_SHORT)]
            if not cut and odd_size(f):
                cut = [odd_size(f)]
            if cut:
                text = f"{os.path.basename(f)} is cut short ({_flat(cut[0])})"
        except MemoryError:
            raise
        except Exception as e:
            text = _flat(f"{os.path.basename(f)}: {type(e).__name__}: {e}")
        if text and problems is None:
            raise ReadError(text)
        if text:
            problems.append(text)
            log.warning("%s", text)
        if part is not None:
            st += part
    return st


def read_own_day(pattern: str, day: UTCDateTime, lo: UTCDateTime | None = None,
                 hi: UTCDateTime | None = None, problems: list | None = None) -> obspy.Stream:
    """The seismometer traces of the files of one day, cut to that day (and to [lo, hi] when given)."""
    st = read_files(pattern, lo, hi, problems)
    out = obspy.Stream()
    for tr in st:
        if tr.stats.channel[-1].upper() not in ENZ or tr.stats.npts == 0:
            continue
        half = 0.5 * tr.stats.delta                # the day owns the samples nearest to its own grid
        start, end = day - half, day + 86400 - half - 1e-6
        tr.trim(max(start, lo - half) if lo else start, min(end, hi) if hi else end, nearest_sample=False)
        if tr.stats.npts > 0:
            tr.data = np.asarray(tr.data, dtype=np.float64)     # one type, or merge refuses mixed files
            out.append(tr)
    return out


def load_day(patterns: list, day: UTCDateTime, t0: UTCDateTime, npts: int, need_prev: bool,
             need_next: bool, problems: list | None = None) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Counts (3, npts) on the grid from ``t0``, rows E N Z, the (3, npts) marks of recorded samples, and the
    sampling rate of the files. None when no component has data on the grid.

    patterns: globs of the day before, the day and the day after (None when there is no file).
    problems: None, and a file that cannot be read or is cut short is a read error (also of a neighbour day
    that is needed). A list, and the reason is added to it and the rest is used.
    """
    try:
        st = read_own_day(patterns[1], day, problems=problems)
    except (ReadError, MemoryError):
        raise
    except Exception as e:
        raise ReadError(f"{type(e).__name__}: {e}") from e

    def key(tr) -> tuple:
        return tr.stats.channel, round(float(tr.stats.sampling_rate), 3)

    count: dict = {}                               # two channel codes or two rates on one row: the one with
    for tr in st:                                  # more samples (pieces at another rate become a gap)
        row = ENZ[tr.stats.channel[-1].upper()]
        count.setdefault(row, {})
        count[row][key(tr)] = count[row].get(key(tr), 0) + tr.stats.npts
    keep = {max(c, key=c.get) for c in count.values()}
    st = obspy.Stream([tr for tr in st if key(tr) in keep])
    if not st:
        return None
    rate: dict = {}
    for tr in st:
        rate.setdefault(tr.stats.channel, tr.stats.sampling_rate)
    codes = (st[0].stats.network, st[0].stats.station, st[0].stats.location)
    for tr in st:
        tr.stats.network, tr.stats.station, tr.stats.location = codes
        tr.stats.sampling_rate = rate[tr.stats.channel]
    end = t0 + npts / FS
    for want, pattern, other, lo, hi in ((need_prev, patterns[0], day - 86400, t0, day),
                                         (need_next, patterns[2], day + 86400, day + 86400, end)):
        if not (want and pattern):
            continue
        seen: list | None = None if problems is None else []
        try:
            more = read_own_day(pattern, other, lo, hi, problems=seen)
        except MemoryError:
            raise
        except Exception as e:
            raise ReadError(f"neighbour day {e if isinstance(e, ReadError) else type(e).__name__ + ': ' + str(e)}") from e
        if seen:
            problems.extend(f"neighbour day {text}" for text in seen)
        for tr in more:
            if key(tr) in keep:
                tr.stats.network, tr.stats.station, tr.stats.location = codes    # one id, so they merge
                tr.stats.sampling_rate = rate[tr.stats.channel]
                st.append(tr)
    fs_orig = float(max(rate.values()))
    raw = np.zeros((3, npts), dtype=np.float64)
    valid = np.zeros((3, npts), dtype=bool)
    overlap = np.zeros((3, npts), dtype=bool)

    def mark(mask_row: np.ndarray, start: UTCDateTime, end: UTCDateTime) -> None:
        a = max(0, int(round((start - t0) * FS)))
        b = min(npts, int(round((end - t0) * FS)) + 1)
        if b > a:
            mask_row[a:b] = True

    last: dict = {}                                # per channel: the piece that reaches furthest, as read
    differ: dict = {}                              # per channel: spans where two pieces overlap and differ
    for tr in sorted(st, key=lambda x: (x.stats.channel, x.stats.starttime)):
        row = ENZ[tr.stats.channel[-1].upper()]
        before = last.get(tr.stats.channel)
        prev_end = before.stats.endtime if before is not None else None
        if before is None or tr.stats.endtime > prev_end:
            last[tr.stats.channel] = tr.copy()
        if prev_end is not None and tr.stats.starttime <= prev_end:      # two pieces of one file overlap
            both_end = min(prev_end, tr.stats.endtime)
            mine = tr.slice(tr.stats.starttime, both_end).data
            theirs = before.slice(tr.stats.starttime - 0.5 * tr.stats.delta, both_end + 0.5 * tr.stats.delta,
                                  nearest_sample=False).data
            if not (len(mine) == len(theirs) and np.array_equal(mine, theirs)):   # a plain repeat is no fault
                mark(overlap[row], tr.stats.starttime, both_end)
                differ.setdefault(tr.stats.channel, []).append((tr.stats.starttime, both_end))
            tr.trim(prev_end + 0.5 * tr.stats.delta, nearest_sample=False)
    st = obspy.Stream([tr for tr in st if tr.stats.npts > 0])
    st.merge(method=-1)                            # pieces that follow each other become one: a dead stretch
    by_chan: dict = {}                             # is then seen whole
    for tr in st:
        by_chan.setdefault(tr.stats.channel, []).append(tr)
    for chan, pieces in by_chan.items():
        row = ENZ[chan[-1].upper()]
        step = flat_rule([np.asarray(tr.data) for tr in pieces], float(rate[chan]))
        for tr in pieces:
            spans = flat_spans(tr, step)
            for start, end in spans:
                mark(valid[row], start, end)
            fill_outside(tr, spans)
    valid &= ~overlap
    st.merge(fill_value="interpolate")
    edge = {}                                      # per channel: samples at each end touched by the padding
    for tr in st:
        fill_spans(tr, differ.get(tr.stats.channel, []), inside=True)   # before the filter, which would ring
        if tr.stats.sampling_rate != FS:
            edge[tr.stats.channel] = to_grid_rate(tr)
    grid = np.arange(npts)
    covered = np.zeros((3, npts), dtype=bool)
    for tr in st:
        row = ENZ[tr.stats.channel[-1].upper()]
        a = int(round((tr.stats.starttime - t0) * FS))
        lo, hi = max(0, a), min(npts, a + tr.stats.npts)
        if hi > lo:
            raw[row, lo:hi] = tr.data[lo - a:hi - a]
            skip = edge.get(tr.stats.channel, 0)
            covered[row, max(lo, a + skip):min(hi, a + tr.stats.npts - skip)] = True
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
    except (OSError, ValueError):                  # also bytes that are no text: the worker reports the file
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


def sync_folder(folder: str) -> None:
    """Put the names of a folder on the disk (after a rename)."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_rows(rows: list, out_file: str) -> None:
    df = pd.DataFrame(rows, columns=W.COLUMNS)
    for c in W.INT_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    tmp = f"{out_file}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False, float_format="%.5g", compression="gzip")
    with open(tmp, "rb") as f:                     # on the disk before the name exists (a power cut, a full disk)
        os.fsync(f.fileno())
    if os.path.getsize(tmp) == 0:
        raise OSError(f"{tmp}: nothing written")
    os.replace(tmp, out_file)


def written(out_file: str) -> bool:
    """True when the file of an instrument exists and is not empty."""
    try:
        return os.path.getsize(out_file) > 0
    except OSError:
        return False


def _text(e: Exception) -> str:
    return _flat(f"{type(e).__name__}: {e}")[:160]


def _has_amplitude(row: dict) -> bool:
    return any(np.isfinite(row[f"WA0_{c}_pk"]) for c in W.COMPONENTS)


def measure_instrument(job: tuple) -> tuple[str, int, str, bool]:
    """Measure one instrument and write its file. Returns (instrument, rows written, note, troubled).

    A troubled instrument is one whose result cannot be trusted as it is: a file could not be read, memory ran
    out the measurement failed, or many of its pairs have no data. Without ``keep_failed`` it gets no file, so
    the next run tries again. With ``keep_failed`` its rows (what could be measured; every row names the
    trouble) go to a file with UNSURE added to the name, and ``main`` gives it its name only when the day
    accepts it. Memory that ran out is never kept: it is a matter of the run, not of the files.
    """
    wfid, patterns, csv, out_file, xml_dir, year, jday, keep_failed = job
    rows, note, trouble = [], "", ""
    step = "pick CSV: "
    try:
        pairs = read_pairs(csv)
        step = ""
        rows = [dict(W.empty_row(), **k) for k in pairs.to_dict("records")]
        note, trouble = _measure(rows, pairs, wfid, patterns, xml_dir, year, jday, keep_failed)
    except MemoryError as e:
        return wfid, 0, f"read error (out of memory: {_text(e)})", True
    except (ReadError, OSError) as e:                # may pass by itself
        trouble = _flat(f"read error ({step}{e if isinstance(e, ReadError) else _text(e)})")[:300]
    except Exception as e:                           # most likely the same on every run
        trouble = f"failed ({step}{_text(e)})"
    if trouble and not keep_failed:
        return wfid, 0, trouble, True
    for row in rows:
        if not row["note"] and (trouble or not _has_amplitude(row)):
            row["note"] = trouble or note
    write_rows(rows, out_file + UNSURE if trouble else out_file)
    return wfid, len(rows), trouble or note, bool(trouble)


def _measure(rows: list, pairs: pd.DataFrame, wfid: str, patterns: list, xml_dir: str, year: int, jday: int,
             lenient: bool = False) -> tuple[str, str]:
    """Fill the rows of one instrument. Returns (note for all rows when nothing could be tried, trouble).

    A row that stays empty gets its own note: ``no data in the window``, ``no response`` (data, and the
    response could not be removed), ``not measured`` (pick order, channel type or a pick outside the day), or
    ``failed`` with the error. The picks were made on these waveforms, so a pair without data is not expected.
    When EMPTY_PAIRS_MIN pairs and EMPTY_PAIRS_SHARE of the pairs have no data or failed, the files were perhaps
    not read in full (a file cut short is read without an error): that is the trouble returned. A pair counts
    as well when one component has no sample in its amplitude window although that component has data
    elsewhere in the day and another component has data in the window (one file of three cut short). ``lenient``:
    a neighbour day that cannot be read is trouble too, and the day is measured without it.
    """
    if not len(pairs):
        return "", ""
    if not patterns[1]:
        return "no waveform", ""
    net, sta, loc, chn2 = wfid.split(".")
    inv = inventory(xml_dir, net, sta)
    if inv is None:
        return "no station file", ""
    day = UTCDateTime(year=year, julday=jday)
    t0 = day - PRE_SEC
    npts = int(round((86400 + PRE_SEC + POST_SEC) * FS))
    p_idx = np.zeros(len(pairs), dtype=np.int64)
    s_idx = np.zeros(len(pairs), dtype=np.int64)
    readable = np.ones(len(pairs), dtype=bool)
    for k, (p_time, s_time) in enumerate(zip(pairs.p_time, pairs.s_time)):
        try:
            p_idx[k] = int(round((UTCDateTime(p_time) - t0) * FS))
            s_idx[k] = int(round((UTCDateTime(s_time) - t0) * FS))
        except Exception:
            readable[k] = False
            rows[k]["note"] = "not measured (pick time not readable)"
    if not readable.any():
        return "", ""
    problems: list | None = [] if lenient else None
    loaded = load_day(patterns, day, t0, npts,
                      need_prev=bool(p_idx[readable].min() < (PRE_SEC + NEED_PREV_SEC) * FS),
                      need_next=bool(s_idx[readable].max() > (PRE_SEC + 86400 - NEED_NEXT_SEC) * FS),
                      problems=problems)
    if loaded is None:
        raise ReadError("the waveform files hold no recorded sample of the day")
    raw, valid, fs_orig = loaded
    order = np.sort(np.unique(p_idx[readable]))
    alive = valid.any(axis=1)
    lost = 0
    for k in np.flatnonzero(readable):
        at = int(np.searchsorted(order, p_idx[k]))
        prev_p = int(order[at - 1]) if at > 0 else None
        next_p = int(order[at + 1]) if at + 1 < len(order) else None
        row = rows[k]
        try:
            row.update(W.measure_pair(raw, int(p_idx[k]), int(s_idx[k]), inv, net, sta, loc, chn2, t0,
                                      prev_p_idx=prev_p, next_p_idx=next_p, valid=valid))
        except MemoryError:
            raise
        except Exception as e:
            row.update(W.empty_row(), **{c: row[c] for c in W.KEY_COLUMNS})
            row["note"] = f"failed ({_text(e)})"
        row["fs_orig"] = fs_orig
        if _has_amplitude(row):
            gaps = [row[f"gap_sig_{c}"] for c in W.COMPONENTS]
            lost += any(alive[i] and np.isfinite(g) and g >= 1 for i, g in enumerate(gaps))
            continue
        if not row["note"]:
            gaps = [row[f"gap_sig_{c}"] for c in W.COMPONENTS]
            if not row["kind"]:
                row["note"] = "not measured (pick order or channel type or pick outside the day)"
            elif any(np.isfinite(g) and g < 1 for g in gaps):
                row["note"] = "no response"
            else:
                row["note"] = "no data in the window"
        lost += row["note"] == "no data in the window" or row["note"].startswith("failed")
    if lost >= EMPTY_PAIRS_MIN and lost >= EMPTY_PAIRS_SHARE * len(rows):
        return "", f"read error ({lost} of {len(rows)} pairs have no data in the window of a component or failed)"
    if problems:
        return "", _flat(f"read error ({problems[0]})")[:300]
    return "", ""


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
    ap.add_argument("--max-trouble", type=float, default=MAX_UNREAD_SHARE,
                    help="largest share of the instruments that may be in trouble (unreadable files, many pairs "
                         "without data); above it, and above two instruments, nothing of them is kept (1: any)")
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
    try:
        csvs = {n[len("picks_"):-len(".csv")]: os.path.join(pick_dir, n) for n in names_in(pick_dir)
                if n.startswith("picks_") and n.endswith(".csv")}
    except ReadError as e:
        log.error("%s the pick folder could not be listed (%s); nothing written", tag, e)
        return 1
    if not csvs:
        log.warning("%s no pick CSVs under %s", tag, pick_dir)
        return 0
    day = UTCDateTime(year=a.year, julday=a.julday)
    days = [day - 86400, day, day + 86400]
    try:
        lists = [list_instruments(a.datadir, a.layout, d.year, d.julday) for d in days]
    except ReadError as e:
        log.error("%s the archive could not be listed (%s); nothing written", tag, e)
        return 1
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
        todo = [w for w in todo if not written(out_of(w))]
    with_wave = [w for w in csvs if w in lists[1]]
    if not any(os.path.exists(os.path.join(a.xml_dir, ".".join(w.split(".")[:2]) + ".xml")) for w in with_wave):
        log.error("%s no <NET>.<STA>.xml in %s for any instrument of the day; nothing written", tag, a.xml_dir)
        return 2
    os.makedirs(day_dir, exist_ok=True)
    for stale in glob.glob(f"{day_dir}/wa_*.tmp.*") + glob.glob(f"{day_dir}/wa_*{UNSURE}"):   # of a killed run
        os.remove(stale)
    if a.overwrite and os.path.exists(os.path.join(day_dir, ".done")):
        os.remove(os.path.join(day_dir, ".done"))        # not finished again until this run says so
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
    if a.overwrite:                                    # no old file may stand in for one that is not made again
        for w in todo:
            if os.path.exists(out_of(w)):
                os.remove(out_of(w))
    log.info("%s %d instruments, %d with waveforms", tag, len(jobs), sum(j[1][1] is not None for j in jobs))
    pairs, notes, failed, troubled = 0, {}, [], []

    def results():
        if a.workers <= 1:                           # no pool: one process, in order
            yield from map(measure_instrument, jobs)
            return
        pool = ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_start)
        try:
            for done in as_completed([pool.submit(measure_instrument, job) for job in jobs]):
                yield done.result()
        except BaseException:                        # stopped or broken: leave no worker behind
            workers = list((getattr(pool, "_processes", None) or {}).values())
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:                        # Python before 3.9
                pool.shutdown(wait=False)
            for p in workers:
                p.kill()
            raise
        pool.shutdown()

    try:
        for wfid, n, note, trouble in results():
            pairs += n
            key = note.split(" (")[0]
            if key:
                notes[key] = notes.get(key, 0) + 1
            if trouble:
                troubled.append(wfid)
                failed.append(f"{wfid} {note}")
                log.warning("%s %s: %s", tag, wfid, note)
    except BrokenProcessPool:
        log.error("%s a worker process was killed (memory?); run the day again with fewer workers", tag)
        return 1
    # So many troubled instruments are a fault of the day (a mount, the memory), not of single files: none is kept.
    too_many = a.max_trouble < 1 and len(troubled) > max(2, a.max_trouble * len(csvs))
    for w in troubled:
        if not os.path.exists(out_of(w) + UNSURE):
            continue
        if too_many:
            os.remove(out_of(w) + UNSURE)
        else:
            os.replace(out_of(w) + UNSURE, out_of(w))
    if too_many:
        log.error("%s %d of %d instruments are in trouble (limit %.0f %%, --max-trouble): no row of them is "
                  "kept and the day is not finished. See failed.txt", tag, len(troubled), len(csvs),
                  100 * a.max_trouble)
    unread = len(held) + sum(not written(out_of(w)) for w in troubled)
    log.info("%s %d pairs written; %s", tag, pairs, notes or "all instruments measured")
    failed += [f"{w} no waveform file (over --max-missing)" for w in held]
    if failed or os.path.exists(os.path.join(day_dir, "failed.txt")):
        with open(os.path.join(day_dir, "failed.txt"), "a") as f:
            f.write(f"# run of {UTCDateTime()}: the lines of the last run are the ones that count\n"
                    + "".join(_flat(x) + "\n" for x in failed)
                    + ("" if failed else "# none in trouble in this run\n"))
    with open(os.path.join(day_dir, "run_info.txt"), "a") as f:
        f.write(f"{UTCDateTime()} {W.WA_NOISE_VERSION} {DAILY_VERSION} numpy-{np.__version__} scipy-{scipy.__version__} "
                f"pandas-{pd.__version__} python-{sys.version.split()[0]} instruments={len(jobs)} pairs={pairs} "
                f"troubled={len(troubled)} args={' '.join(sys.argv[1:] if argv is None else argv)}\n")
    sync_folder(day_dir)
    if not a.stations and not unread and all(written(out_of(w)) for w in csvs):
        open(os.path.join(day_dir, ".done"), "w").close()
        sync_folder(day_dir)
        log.info("%s day complete", tag)
    if held or too_many:
        return 1
    return 3 if unread else 0


def _stop(*_) -> None:
    raise SystemExit(143)


def _worker_start() -> None:
    """A worker must die of a stop signal. With the handler of the main process (inherited) the signal became
    an error inside its task, and a pool that had lost a worker then waited for the others for ever."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)             # a stop from outside ends the workers too
    sys.exit(main())
