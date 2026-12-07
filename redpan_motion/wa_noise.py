"""Wood-Anderson amplitudes of one P-S pair with their noise, measured once for a later magnitude step.

``WA_amp_disp_mm`` follows CWA's rule, which adds a 1-25 Hz band-pass only when the record is quiet, so the noise
of the day enters the amplitude, and nothing about the noise is stored. This module measures every pair with the
same fixed processing and stores the noise next to the signal. It decides nothing: no threshold, no rejection.
It does not touch ``WA_amp_disp_mm`` or the pick table.

Processing of one pair (version ``WA_NOISE_VERSION``):
  1. cut: 90 s before the amplitude window to 60 s after it
  2. detrend and band-pass 0.075-35 Hz (1 corner, zero phase), response removed to velocity (acceleration for
     accelerometers) with water level 60: the same steps as ``full_response_amplitudes``
  3. standard Wood-Anderson of IASPEI (period 0.8 s, damping 0.7, magnification 2080)
  4. seven fixed bands: WA0 no extra filter, band-pass from 0.5, 0.75, 1, 2 and 4 Hz to 25 Hz (4 corners,
     zero phase): WA05, WA075, WA10, WA20, WA40, and WA05L10: band-pass 0.5-10 Hz (3 corners, zero phase), the
     band of the California networks (Uhrhammer et al., 2011)
Constants of the instrument and the two peak definitions follow the IASPEI standard procedure for ML (2013).
The low cut of WA0 is the 0.075 Hz filter of step 2 alone.

Windows (seconds from P, ``sp`` = S - P):
  amplitude window   -1 to sp + min(1.1 sp + 0.8 sp, 80), as the magnitude window of ``WA_amp_disp_mm``
  cut window         the same start, ended 3 s before the next P pick at the instrument when that is earlier,
                     but never before S + max(2, 0.3 sp)
  S window           S to S + max(2, sp), ended at the end of the cut window
  noise window       ends 5 s before P (a zero-phase filter spreads a strong onset up to 3 s backwards), has the
                     length of the amplitude window, 60 s at most
  noise blocks       twelve blocks of 5 s, from 65 s to 5 s before P

For each band and each component (E, N, Z), in mm, column ``<band>_<component>_<name>``:
  pk       largest zero-to-peak value in the amplitude window
  p2t      half of the largest peak-to-adjacent-trough swing in the amplitude window (the IASPEI default)
  per      period of that swing in seconds: twice the time from the peak to the trough
  pkc      peak in the cut window
  srms     root mean square in the S window
  npk      peak in the noise window
  nbpk     median of the peaks of the noise blocks: a noise level that a spike or an earlier quake in a part of
           the window does not change
  nbrms    median of the root mean squares of the noise blocks
Samples that were not recorded (padding or a filled gap) are left out of the noise numbers.

A component without any recorded sample in the amplitude window gets no numbers.

For the pair:
  sp_s                S - P
  win_end_s           end of the amplitude window, seconds after P
  cut_end_s           end of the cut window, seconds after P
  s_win_s             length of the S window
  noise_win_s         length of the noise window
  prev_p_s, next_p_s  seconds from the previous P pick at the instrument to this P, and from this P to the next
  tpk_WA0, tpk_WA10   time of the largest horizontal peak in the amplitude window, seconds after P
  peak_motion         largest ground velocity (m/s), for accelerometers acceleration (m/s2), of the three
                      components in the amplitude window
  kind                VEL or ACC
  fs_orig             sampling rate of the record before it was brought to 100 Hz (filled by the day tool)
  note                why the amplitudes are empty, when they are (filled by the day tool)
  version             WA_NOISE_VERSION and the ObsPy version
and for each component (E, N, Z):
  chan_               channel code whose response was used (HH1 for a station registered that way)
  az_                 azimuth of that channel in the station file, degrees from north (E and N only)
  sens_               total sensitivity of the response that was used (counts per m/s or per m/s2)
  gap_sig_            share of the amplitude window that was not recorded
  gap_noise_          share of the noise window that was not recorded
  noise_blocks_       number of noise blocks that are fully recorded
  raw_min_, raw_max_  smallest and largest recorded count in the amplitude window (for a clipping check against
                      the range of the digitizer)
The day tool adds the keys of the pair in the pick table: id, pick_idx, p_time, s_time.
"""
from __future__ import annotations

import numpy as np
import obspy
from obspy import Trace
from obspy.signal.filter import bandpass

from .response import (ACC_CHN_SET, FS, MAG_WINDOW_ALPHA, MAG_WINDOW_PRE_P, MAG_WINDOW_TMAX,
                       MAG_WINDOW_TMIN_RATIO, VEL_CHN_SET, WADATI_VPVS_FACTOR)

WA_NOISE_VERSION = f"wa_noise_2/obspy-{obspy.__version__}"

WA_STD_POLES = [-5.49779 - 5.60886j, -5.49779 + 5.60886j]        # IASPEI: T0 0.8 s, h 0.7
WA_STD_PAZ = {'VEL': {'sensitivity': 2080.0, 'zeros': [0j], 'poles': WA_STD_POLES, 'gain': 1.0},
              'ACC': {'sensitivity': 2080.0, 'zeros': [], 'poles': WA_STD_POLES, 'gain': 1.0}}

# name, low corner, high corner (Hz), corners
BANDS = (('WA0', None, None, 0), ('WA05', 0.5, 25.0, 4), ('WA075', 0.75, 25.0, 4), ('WA10', 1.0, 25.0, 4),
         ('WA20', 2.0, 25.0, 4), ('WA40', 4.0, 25.0, 4), ('WA05L10', 0.5, 10.0, 3))
BAND_NAMES = tuple(b[0] for b in BANDS)
COMPONENTS = ('E', 'N', 'Z')
MEASURES = ('pk', 'p2t', 'per', 'pkc', 'srms', 'npk', 'nbpk', 'nbrms')

PRE_MARGIN_SEC = 90.0
POST_MARGIN_SEC = 60.0
NOISE_GAP_SEC = 5.0
NOISE_MAX_SEC = 60.0
NOISE_MIN_SEC = 5.0
BLOCK_SEC = 5.0
N_BLOCKS = 12
NEXT_PICK_GAP_SEC = 3.0
MIN_CODA_SEC = 2.0
MIN_CODA_FACTOR = 0.3
S_WIN_MIN_SEC = 2.0

AMP_COLUMNS = [f'{band}_{comp}_{m}' for band in BAND_NAMES for comp in COMPONENTS for m in MEASURES]
KEY_COLUMNS = ['id', 'pick_idx', 'p_time', 's_time']
# A station file may register the components as 1 2 3 (N E Z): borehole sensors, and horizontals that are not
# aligned. Kept here, so the result does not depend on the table of another module.
NUMBERED = {'E': '2', 'N': '1', 'Z': '3'}
PER_COMPONENT = ('chan', 'az', 'sens', 'gap_sig', 'gap_noise', 'noise_blocks', 'raw_min', 'raw_max')
PAIR_COLUMNS = (['sp_s', 'win_end_s', 'cut_end_s', 's_win_s', 'noise_win_s', 'prev_p_s', 'next_p_s', 'tpk_WA0',
                 'tpk_WA10', 'peak_motion', 'kind', 'fs_orig', 'note', 'version']
                + [f'{name}_{comp}' for name in PER_COMPONENT for comp in COMPONENTS if (name, comp) != ('az', 'Z')])
TEXT_COLUMNS = ['kind', 'note', 'version'] + [f'chan_{comp}' for comp in COMPONENTS]
INT_COLUMNS = ['pick_idx'] + [f'{name}_{comp}' for name in ('noise_blocks', 'raw_min', 'raw_max')
                              for comp in COMPONENTS]
COLUMNS = KEY_COLUMNS + PAIR_COLUMNS + AMP_COLUMNS


def empty_row() -> dict:
    """All measured columns without a value."""
    row = {c: float('nan') for c in PAIR_COLUMNS + AMP_COLUMNS}
    row.update({c: '' for c in TEXT_COLUMNS})
    row['version'] = WA_NOISE_VERSION
    return row


def windows(p_idx: int, s_idx: int, npts: int, next_p_idx: int | None = None, fs: float = FS) -> dict:
    """Sample ranges of one pair on the day grid: amplitude window, cut window, S window, cut of the record."""
    sp = s_idx - p_idx
    sp_sec = sp / fs
    t_post = min(MAG_WINDOW_TMIN_RATIO * sp_sec + MAG_WINDOW_ALPHA * WADATI_VPVS_FACTOR * sp_sec, MAG_WINDOW_TMAX)
    lo = max(0, p_idx - int(MAG_WINDOW_PRE_P * fs))
    hi = min(npts, s_idx + int(t_post * fs))
    cut_end = hi
    if next_p_idx is not None and next_p_idx > p_idx:
        floor = min(s_idx + max(int(MIN_CODA_SEC * fs), int(MIN_CODA_FACTOR * sp)), hi)
        cut_end = min(hi, max(next_p_idx - int(NEXT_PICK_GAP_SEC * fs), floor))
    s_hi = min(s_idx + max(int(S_WIN_MIN_SEC * fs), sp), cut_end)
    return dict(lo=lo, hi=hi, cut_end=cut_end, s_lo=s_idx, s_hi=s_hi,
                rec_lo=max(0, lo - int(PRE_MARGIN_SEC * fs)), rec_hi=min(npts, hi + int(POST_MARGIN_SEC * fs)))


def corrected_traces(raw_counts: np.ndarray, rec_lo: int, rec_hi: int, inv, net: str, sta: str, loc: str,
                     chn_pre: str, t0, kind: str, comps: tuple = COMPONENTS, t_ref=None) -> tuple[dict, dict]:
    """Response-corrected record of each component: ({component: trace}, {component: channel code used}).

    The steps and the channel and location fallbacks of ``full_response_amplitudes``. A component whose response
    cannot be removed is left out. The response is the one valid at ``t_ref`` (the P time; default: the start
    of the cut). The cut starts 90 s or more before P, so the start can lie before a change of the instrument.
    """
    phys, used = {}, {}
    for ci, comp in enumerate(COMPONENTS):
        if comp not in comps:
            continue
        chn0 = f'{chn_pre}{comp}'
        tr = Trace(data=raw_counts[ci, rec_lo:rec_hi].astype(np.float64))
        tr.stats.network, tr.stats.station, tr.stats.location = net, sta, loc
        tr.stats.channel, tr.stats.sampling_rate = chn0, FS
        tr.stats.starttime = t0 + rec_lo / FS
        try:
            tr.detrend('simple').filter('bandpass', freqmin=0.075, freqmax=35.0, corners=1, zerophase=True)
        except Exception:
            continue
        done = False
        for chn in (chn0, f'{chn_pre}{NUMBERED[comp]}'):
            for lc in [loc] + [x for x in ('', '--') if x != loc]:
                tr.stats.channel, tr.stats.location = chn, lc
                try:
                    tr.stats.response = inv.get_response(tr.id, t_ref or tr.stats.starttime)
                    tr.remove_response(output=kind, water_level=60)
                except Exception:
                    continue
                done = True
                break
            if done:
                break
        if done and np.all(np.isfinite(tr.data)):
            phys[comp], used[comp] = tr, tr.stats.channel
    return phys, used


def simulate_bands(phys: dict, kind: str) -> dict:
    """{band: {component: Wood-Anderson record in mm}} of the response-corrected traces."""
    out: dict = {band: {} for band in BAND_NAMES}
    for comp, tr in phys.items():
        sim = tr.copy()
        sim.simulate(paz_remove=None, paz_simulate=WA_STD_PAZ[kind], taper=True, taper_fraction=0.005)
        wa = np.asarray(sim.data, dtype=np.float64) * 1000.0
        for band, low, high, corners in BANDS:
            out[band][comp] = wa if low is None else bandpass(wa, low, high, FS, corners=corners, zerophase=True)
    return out


def _peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if len(x) else float('nan')


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else float('nan')


def swing(x: np.ndarray, fs: float = FS) -> tuple[float, float]:
    """Half of the largest peak-to-adjacent-trough swing of a record, and its period in seconds."""
    keep = np.concatenate([[True], np.diff(x) != 0])        # a flat top counts as one point
    x = x[keep]
    at = np.flatnonzero(keep)
    d = np.diff(x)
    turn = np.flatnonzero(d[:-1] * d[1:] < 0) + 1
    if len(turn) < 2:
        return float('nan'), float('nan')
    step = np.abs(np.diff(x[turn]))
    k = int(np.argmax(step))
    return float(step[k] / 2.0), float(2.0 * (at[turn[k + 1]] - at[turn[k]]) / fs)


def noise_ranges(p_rel: int, win_len: int, valid: np.ndarray, fs: float = FS) -> tuple[int, int, np.ndarray, list]:
    """Noise window (lo, hi), its recorded samples (index array) and the fully recorded noise blocks (ranges)."""
    hi = max(0, p_rel - int(NOISE_GAP_SEC * fs))
    lo = max(0, hi - min(win_len, int(NOISE_MAX_SEC * fs)))
    idx = lo + np.flatnonzero(valid[lo:hi])
    n = int(BLOCK_SEC * fs)
    blocks = []
    for k in range(N_BLOCKS):
        b_hi = hi - k * n
        b_lo = b_hi - n
        if b_lo >= 0 and valid[b_lo:b_hi].all():
            blocks.append((b_lo, b_hi))
    return lo, hi, idx, blocks


def measure_pair(raw_counts: np.ndarray, p_idx: int, s_idx: int, inv, net: str, sta: str, loc: str, chn_pre: str,
                 t0, prev_p_idx: int | None = None, next_p_idx: int | None = None,
                 valid: np.ndarray | None = None) -> dict:
    """All measured columns of one pair (see the module text).

    raw_counts   (3, npts) counts on the day grid, rows E, N, Z
    p_idx, s_idx, prev_p_idx, next_p_idx   samples on that grid (the last two may be None)
    t0           time of sample 0
    valid        (3, npts) boolean, False where a sample of that component was not recorded (or None: all recorded)
    """
    row = empty_row()
    fs = FS
    npts = raw_counts.shape[1]
    row['sp_s'] = round((s_idx - p_idx) / fs, 2)
    if prev_p_idx is not None:
        row['prev_p_s'] = round((p_idx - prev_p_idx) / fs, 2)
    if next_p_idx is not None:
        row['next_p_s'] = round((next_p_idx - p_idx) / fs, 2)
    pfx = chn_pre.upper()
    kind = 'VEL' if pfx in VEL_CHN_SET else 'ACC' if pfx in ACC_CHN_SET else ''
    if not kind or s_idx <= p_idx or p_idx < 0 or s_idx >= npts or inv is None:
        return row
    w = windows(p_idx, s_idx, npts, next_p_idx, fs)
    if w['hi'] - w['lo'] < 2 or w['rec_hi'] - w['rec_lo'] < 100:
        return row
    row['kind'] = kind
    row['win_end_s'] = round((w['hi'] - p_idx) / fs, 2)
    row['cut_end_s'] = round((w['cut_end'] - p_idx) / fs, 2)
    row['s_win_s'] = round((w['s_hi'] - w['s_lo']) / fs, 2)

    r0 = w['rec_lo']
    lo, hi, cut_end, s_lo, s_hi = (w[k] - r0 for k in ('lo', 'hi', 'cut_end', 's_lo', 's_hi'))
    p_rel = p_idx - r0
    noise, live = {}, []
    for ci, comp in enumerate(COMPONENTS):
        ok = (np.ones(w['rec_hi'] - r0, dtype=bool) if valid is None
              else np.asarray(valid[ci, r0:w['rec_hi']], dtype=bool))
        n_lo, n_hi, n_idx, blocks = noise_ranges(p_rel, hi - lo, ok, fs)
        noise[comp] = (n_idx, blocks)
        row['noise_win_s'] = round((n_hi - n_lo) / fs, 2)
        row[f'gap_sig_{comp}'] = round(1.0 - float(ok[lo:hi].mean()), 4)
        if n_hi > n_lo:
            row[f'gap_noise_{comp}'] = round(1.0 - float(ok[n_lo:n_hi].mean()), 4)
        row[f'noise_blocks_{comp}'] = len(blocks)
        if ok[lo:hi].any():
            live.append(comp)
            seg = raw_counts[ci, w['lo']:w['hi']][ok[lo:hi]]
            row[f'raw_min_{comp}'], row[f'raw_max_{comp}'] = float(seg.min()), float(seg.max())
    if not live:
        return row

    t_p = t0 + p_idx / fs
    phys, used = corrected_traces(raw_counts, r0, w['rec_hi'], inv, net, sta, loc, chn_pre, t0, kind, tuple(live),
                                  t_ref=t_p)
    if not phys:
        return row
    for comp, chan in used.items():
        row[f'chan_{comp}'] = chan
        tr = phys[comp]
        try:
            row[f'sens_{comp}'] = float(inv.get_response(tr.id, t_p).instrument_sensitivity.value)
            if comp != 'Z':
                row[f'az_{comp}'] = float(inv.get_orientation(tr.id, t_p)['azimuth'])
        except Exception:
            pass
    row['peak_motion'] = float(max(_peak(tr.data[lo:hi]) for tr in phys.values()))
    try:
        sets = simulate_bands(phys, kind)
    except Exception:
        return row
    for band in BAND_NAMES:
        for comp, x in sets[band].items():
            if not np.all(np.isfinite(x)):
                continue
            n_idx, blocks = noise[comp]
            key = f'{band}_{comp}_'
            row[key + 'pk'] = _peak(x[lo:hi])
            row[key + 'p2t'], row[key + 'per'] = swing(x[lo:hi], fs)
            row[key + 'pkc'] = _peak(x[lo:cut_end])
            row[key + 'srms'] = _rms(x[s_lo:s_hi])
            if len(n_idx) >= int(NOISE_MIN_SEC * fs):
                row[key + 'npk'] = _peak(x[n_idx])
            if blocks:
                row[key + 'nbpk'] = float(np.median([_peak(x[a:b]) for a, b in blocks]))
                row[key + 'nbrms'] = float(np.median([_rms(x[a:b]) for a, b in blocks]))
        horiz = [np.abs(sets[band][c][lo:hi]) for c in ('E', 'N') if c in sets[band]]
        if band in ('WA0', 'WA10') and horiz:
            row[f'tpk_{band}'] = round((lo + int(np.argmax(np.max(horiz, axis=0))) - p_rel) / fs, 2)
    return row


def spans_mask(spans: list, t_start, npts: int, fs: float = FS) -> np.ndarray:
    """True for the samples of a grid (start ``t_start``, ``npts`` samples) inside any of the (start, end) spans."""
    got = np.zeros(npts, dtype=bool)
    for start, end in spans:
        a = max(0, int(round((start - t_start) * fs)))
        b = min(npts, int(round((end - t_start) * fs)) + 1)
        if b > a:
            got[a:b] = True
    return got
