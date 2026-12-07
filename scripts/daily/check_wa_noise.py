#!/usr/bin/env python
"""Check the output of wa_noise_daily.py for one day against the pick CSVs, and print PASSED or FAILED.

For use where the output cannot be inspected elsewhere. Every line is one check with its numbers. The limits
come from days measured with the same code on full Taiwan days of 2019 and 2024.

    PYTHONPATH=. python scripts/daily/check_wa_noise.py --picks outputs/redpan_picks --out outputs/wa_noise \\
        -y 2024 -j 100

Checks:
  files       every pick CSV of the day has an output file, and the day has its .done marker
  rows        every P-S pair of the pick CSVs has exactly one row, with the same two pick times
  columns     the columns and the version are those of this code
  measured    share of pairs with an amplitude, by sensor code, and the reasons for the empty ones. Pairs
              without a waveform must stay below --max-no-waveform (2 % by default, for a full archive)
  agreement   for clear readings (both horizontals more than 20 times their noise in the 1 Hz band) the new
              unfiltered amplitude against WA_amp_disp_mm: the median of log10(new / old) must lie between 0.00
              and 0.07 for each sensor code (0.03 is expected: damping 0.7 instead of 0.8). The spread is
              printed but not judged (storm days widen it). Sensor codes with fewer than 30 clear readings
              are not judged. Files not at 100 Hz read higher than the old amplitude (see wa_noise_daily.py)
  collapse    pairs whose new amplitude is below a tenth of the old one (a record replaced by a straight line):
              below 1 % of all pairs and below 5 % in every hour of the day
  timing      for clear readings the largest peak lies after P, a median of 0.2 to 4 s after S, and before S
              by more than 0.5 s in fewer than 5 % (a shift between picks and waveforms breaks this)
  components  the E row uses a channel ending in E or 2 and the N row one ending in N or 1, and the azimuth of
              the E channel is that of the N channel plus 90 degrees
  sanity      peak above noise, swing near the peak, noise blocks below the noise peak, periods, gaps
Exit code 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from redpan_motion import wa_noise as W

CLEAR = 20.0
MEDIAN_RANGE = (0.00, 0.07)
COLLAPSE = 0.1                    # new / old below this: the record was not the quake
MIN_CLEAR = 30                    # sensor codes with fewer clear readings are reported but not judged
MIN_MEASURED_SHARE = 0.50         # of the pairs of instruments that have a waveform and a station file


class Report:
    def __init__(self) -> None:
        self.failed: list = []

    def line(self, ok: bool | None, name: str, text: str) -> None:
        mark = "info" if ok is None else ("ok  " if ok else "FAIL")
        sys.stdout.write(f"[{mark}] {name:<10} {text}\n")
        if ok is False:
            self.failed.append(name)


def read_day(picks: str, out: str, year: int, jday: int) -> tuple[pd.DataFrame, pd.DataFrame, list, list]:
    pick_dir = os.path.join(picks, f"{year:04d}", f"{jday:03d}")
    day_dir = os.path.join(out, f"{year:04d}", f"{jday:03d}")
    csvs = sorted(glob.glob(f"{pick_dir}/picks_*.csv"))
    missing, pk_parts, wa_parts = [], [], []
    for csv in csvs:
        wfid = os.path.basename(csv)[len("picks_"):-len(".csv")]
        f = os.path.join(day_dir, f"wa_{wfid}.csv.gz")
        if not os.path.exists(f):
            missing.append(wfid)
            continue
        pk = pd.read_csv(csv, usecols=lambda c: c in ("id", "timestamp", "type", "pick_idx", "WA_amp_disp_mm"),
                         dtype={"id": str, "timestamp": str})
        if "WA_amp_disp_mm" not in pk:
            pk["WA_amp_disp_mm"] = np.nan
        one = pd.read_csv(f, dtype={c: str for c in ["id", "p_time", "s_time"] + W.TEXT_COLUMNS})
        if len(one):                               # frames without rows would spoil the column types
            pk_parts.append(pk)
            wa_parts.append(one)
    pk = pd.concat(pk_parts, ignore_index=True) if pk_parts else pd.DataFrame()
    wa = pd.concat(wa_parts, ignore_index=True) if wa_parts else pd.DataFrame()
    return pk, wa, missing, csvs


def check_day(picks: str, out: str, year: int, jday: int, max_no_waveform: float = 0.02) -> int:
    r = Report()
    pk, wa, missing, csvs = read_day(picks, out, year, jday)
    done = os.path.exists(os.path.join(out, f"{year:04d}", f"{jday:03d}", ".done"))
    sys.stdout.write(f"day {year:04d}/{jday:03d}: {len(csvs)} pick CSVs\n")
    if not csvs:
        r.line(None, "files", "no pick CSVs: nothing to check")
        return finish(r)
    r.line(bool(csvs) and not missing and done, "files",
           f"{len(csvs) - len(missing)} of {len(csvs)} output files, .done {'present' if done else 'missing'}"
           + (f", first missing: {missing[:3]}" if missing else ""))
    if wa.empty:
        r.line(False, "rows", "no output rows to check")
        return finish(r)

    p = pk[pk.type == "p"].set_index(["id", "pick_idx"])
    s = pk[pk.type == "s"].set_index(["id", "pick_idx"])
    pairs = p.join(s.timestamp.rename("s_time"), how="inner")
    w = wa.set_index(["id", "pick_idx"])
    same_keys = len(w) == len(pairs) and not w.index.duplicated().any() and w.index.isin(pairs.index).all()
    same_times = same_keys and (w.p_time == pairs.timestamp.reindex(w.index)).all() \
        and (w.s_time == pairs.s_time.reindex(w.index)).all()
    r.line(bool(same_keys and same_times), "rows", f"{len(w)} rows for {len(pairs)} pairs, pick times "
           + ("equal" if same_times else "NOT equal"))
    versions = sorted(wa.version.dropna().unique())
    r.line(list(wa.columns) == W.COLUMNS and versions == [W.WA_NOISE_VERSION], "columns",
           f"{wa.shape[1]} columns, version {versions}")

    wa["sensor"] = wa.id.str.split(".").str[-1]
    has = wa.WA0_E_pk.notna() | wa.WA0_N_pk.notna()
    notes = wa.note[~has].fillna("(no note)").str.slice(0, 40).value_counts()
    r.line(None, "measured", f"{int(has.sum())} of {len(wa)} pairs ({has.mean():.0%}); empty rows: {notes.to_dict()}")
    for sensor, g in wa.groupby("sensor"):
        r.line(None, "measured", f"  {sensor}: {int(has[g.index].sum())} of {len(g)} pairs, "
               f"{g.id[has[g.index]].nunique()} of {g.id.nunique()} instruments")
    reach = wa.note.isna() | (wa.note == "no data in the window or no response")
    share = float(has[reach].mean()) if reach.any() else 0.0
    empty = ~has & wa.WA0_Z_pk.isna()                # no component at all: such a row must say why
    r.line(share >= MIN_MEASURED_SHARE and not (empty & wa.note.isna()).any(), "measured",
           f"{share:.1%} of the pairs of instruments with a waveform and a station file have an amplitude "
           f"(limit {MIN_MEASURED_SHARE:.0%}); empty rows without a note: {int((empty & wa.note.isna()).sum())}")
    failed = wa.note.fillna("").str.startswith(("failed", "read error"))
    r.line(failed.mean() < 0.01, "measured", f"failed instruments: {wa.id[failed].nunique()} "
           f"({failed.mean():.2%} of pairs, limit 1 %)")
    no_wave = float((wa.note == "no waveform").mean())
    r.line(no_wave <= max_no_waveform, "measured", f"pairs without a waveform {no_wave:.1%} "
           f"(limit {max_no_waveform:.0%}, --max-no-waveform)")
    no_xml = float((wa.note == "no station file").mean())
    r.line(no_xml <= 0.05, "measured", f"pairs without a station file {no_xml:.1%} (limit 5 %)")

    old = pairs.WA_amp_disp_mm.reindex(pd.MultiIndex.from_frame(wa[["id", "pick_idx"]])).to_numpy()
    new = (wa.WA0_E_pk + wa.WA0_N_pk) / 2.0
    clear = (wa.WA10_E_pk > CLEAR * wa.WA10_E_nbpk) & (wa.WA10_N_pk > CLEAR * wa.WA10_N_nbpk) & (old > 0)
    at_100 = wa.fs_orig == 100                      # other rates: the old amplitude lost high frequencies
    ratio = np.log10(new / old)
    judged = 0
    for sensor, g in wa[clear & at_100].groupby("sensor"):
        x = ratio[g.index].dropna()
        if len(x) < MIN_CLEAR:
            r.line(None, "agreement", f"  {sensor}: {len(x)} clear readings, too few to judge")
            continue
        judged += 1
        med, lo, hi = float(x.median()), float(x.quantile(0.05)), float(x.quantile(0.95))
        ok = MEDIAN_RANGE[0] <= med <= MEDIAN_RANGE[1]
        r.line(ok, "agreement", f"  {sensor}: {len(x)} clear readings, log10(new / WA_amp_disp_mm) median "
               f"{med:+.3f} (limits {MEDIAN_RANGE[0]:+.2f} to {MEDIAN_RANGE[1]:+.2f}), 5-95 % {lo:+.3f} to {hi:+.3f}")
    r.line(True if judged else None, "agreement", f"{judged} sensor codes judged"
           + ("" if judged else f": only {int(clear.sum())} clear readings in the day, the agreement is not judged"))

    both = np.isfinite(new) & (old > 0)
    low = both & (new < COLLAPSE * old)
    hour = pd.to_datetime(wa.p_time, format="ISO8601").dt.hour
    by_hour = (low[both].groupby(hour[both]).mean() if both.any() else pd.Series(dtype=float))
    worst = float(by_hour.max()) if len(by_hour) else 0.0
    share = float(low.sum() / max(1, both.sum()))
    r.line(share < 0.01 and worst < 0.05, "collapse", f"new amplitude below a tenth of the old one in {int(low.sum())} "
           f"pairs ({share:.2%}, limit 1 %); worst hour {int(by_hour.idxmax()) if len(by_hour) else '-'} with "
           f"{worst:.1%} (limit 5 %)")

    c = wa[clear]
    if len(c) >= MIN_CLEAR:
        after_s = c.tpk_WA10 - c.sp_s
        med, early, before_p = float(after_s.median()), float((after_s < -0.5).mean()), float((c.tpk_WA10 < 0).mean())
        r.line(0.2 <= med <= 4.0 and early < 0.05 and before_p < 0.01, "timing",
               f"largest peak a median {med:.2f} s after S (0.2 to 4); more than 0.5 s before S in {early:.1%} "
               f"(limit 5 %); before P in {before_p:.1%} (limit 1 %)")
    else:
        r.line(None, "timing", f"only {len(c)} clear readings, not judged")
    m0 = wa[wa.chan_E.notna() & wa.chan_N.notna()]
    names = m0.chan_E.str[-1].isin(["E", "2"]) & m0.chan_N.str[-1].isin(["N", "1"])
    turn = ((m0.az_E - m0.az_N) % 360).round()
    az_ok = (turn[turn.notna()] == 90)
    r.line(bool(names.all()) and (az_ok.mean() > 0.90 if len(az_ok) else False), "components",
           f"channel names right in {names.mean():.1%} of pairs; azimuth of E = azimuth of N + 90 in "
           f"{(az_ok.mean() if len(az_ok) else 0):.1%} (limit 90 %; borehole sensors differ)")

    m = wa[has]
    sig_over_noise = float((m.WA10_E_pk / m.WA10_E_npk).median())
    swing = float((m.WA10_E_p2t / m.WA10_E_pk).median())
    blocks = float((m.WA10_E_nbpk / m.WA10_E_npk).median())
    period = float(m.WA10_E_per.median())
    full_noise = float((m.noise_blocks_E == W.N_BLOCKS).mean())
    gaps = float((m.gap_sig_E > 0).mean())
    r.line(sig_over_noise > 1.2, "sanity", f"median peak / noise peak in the 1 Hz band {sig_over_noise:.2f} (above 1.2)")
    r.line(0.7 <= swing <= 1.0, "sanity", f"median swing / peak {swing:.2f} (0.7 to 1.0)")
    r.line(0.5 <= blocks <= 1.0, "sanity", f"median block noise / noise peak {blocks:.2f} (0.5 to 1.0)")
    r.line(0.05 <= period <= 2.0, "sanity", f"median period of the largest swing {period:.2f} s (0.05 to 2)")
    r.line(full_noise > 0.9, "sanity", f"pairs with all {W.N_BLOCKS} noise blocks {full_noise:.1%} (above 90 %)")
    r.line(gaps < 0.1, "sanity", f"pairs with a gap in the amplitude window {gaps:.2%} (below 10 %)")
    rates = m.fs_orig.value_counts().to_dict()
    r.line(None, "sanity", f"sampling rates of the files {rates}; raw counts above 8,000,000 in "
           f"{int((m[['raw_max_E', 'raw_max_N', 'raw_max_Z']].max(axis=1) > 8e6).sum())} pairs")
    return finish(r)


def finish(r: Report) -> int:
    if r.failed:
        sys.stdout.write(f"CHECK FAILED: {sorted(set(r.failed))}\n")
        return 1
    sys.stdout.write("CHECK PASSED\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check one day of wa_noise_daily.py output")
    ap.add_argument("-y", "--year", type=int, required=True)
    ap.add_argument("-j", "--julday", type=int, required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-no-waveform", type=float, default=0.02,
                    help="largest share of pairs without a waveform (0.02 for a full archive)")
    a = ap.parse_args(argv)
    return check_day(a.picks, a.out, a.year, a.julday, a.max_no_waveform)


if __name__ == "__main__":
    sys.exit(main())
