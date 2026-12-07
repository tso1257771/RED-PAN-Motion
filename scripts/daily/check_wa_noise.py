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
              are not judged alone, and all codes together are judged in the same way. With fewer than 30
              clear readings in the day nothing is judged: with --strict that fails the check (for the trial
              days). Files not at 100 Hz read higher than the old amplitude (see wa_noise_daily.py).
              Each instrument with 10 or more clear readings is judged alone with wider limits (-0.05 to
              0.15): more than a tenth of them outside (and more than one) fails the check. Of all clear
              readings fewer than a tenth may lie outside -0.07 to 0.13 (0 to 2.3 % on six days): a wrong
              gain of a part of the instruments shows here on a day with few readings for each
  collapse    pairs whose new amplitude is below a tenth of the old one (a record replaced by a straight line):
              below 1 % of all pairs and below 5 % in every hour of the day that has 20 pairs or more (and three such pairs)
  timing      for clear readings with S-P below 10 s the largest peak lies after P, a median of 0.1 to 3 s after S, and before S
              by more than 0.5 s in fewer than 5 % (a shift between picks and waveforms breaks this)
  components  the E row uses a channel ending in E or 2 and the N row one ending in N or 1, and the azimuth of
              the E channel is that of the N channel plus 90 degrees
  sanity      peak above noise (and not far above), swing near the peak, noise blocks below the noise peak,
              periods, gaps, the three components measured and of like size, the band-passed peak not above the
              unfiltered one
A pick CSV or an output file that cannot be read fails the check "files".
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
MIN_MEASURED_SHARE = 0.90         # of the pairs of instruments that have a waveform and a station file
ONE_RANGE = (-0.05, 0.15)         # median of one instrument (0.007 to 0.074 on 84 instruments of six days)
FAR_RANGE, FAR_SHARE = (-0.07, 0.13), 0.10    # clear readings this far from the expected ratio, and their limit
MIN_ONE = 10                      # clear readings that an instrument needs to be judged alone
NEAR_SP_S = 10.0                  # the timing is judged on quakes this near
MIN_HOUR = 20                     # pairs that an hour needs to be judged alone


class Report:
    def __init__(self) -> None:
        self.failed: list = []

    def line(self, ok: bool | None, name: str, text: str) -> None:
        mark = "info" if ok is None else ("ok  " if ok else "FAIL")
        sys.stdout.write(f"[{mark}] {name:<10} {text}\n")
        if ok is not None and not ok:              # also a numpy False, which is not the object False
            self.failed.append(name)


def read_day(picks: str, out: str, year: int, jday: int) -> tuple[pd.DataFrame, pd.DataFrame, list, list, list]:
    pick_dir = os.path.join(picks, f"{year:04d}", f"{jday:03d}")
    day_dir = os.path.join(out, f"{year:04d}", f"{jday:03d}")
    csvs = sorted(glob.glob(f"{pick_dir}/picks_*.csv"))
    missing, unread, pk_parts, wa_parts = [], [], [], []
    for csv in csvs:
        wfid = os.path.basename(csv)[len("picks_"):-len(".csv")]
        f = os.path.join(day_dir, f"wa_{wfid}.csv.gz")
        if not os.path.exists(f):
            missing.append(wfid)
            continue
        try:
            pk = pd.read_csv(csv, usecols=lambda c: c in ("id", "timestamp", "type", "pick_idx", "WA_amp_disp_mm"),
                             dtype={"id": str, "timestamp": str})
            if "WA_amp_disp_mm" not in pk:
                pk["WA_amp_disp_mm"] = np.nan
            one = pd.read_csv(f, dtype={c: str for c in ["id", "p_time", "s_time"] + W.TEXT_COLUMNS})
        except Exception as e:                     # a file that cannot be read is a finding, not a crash
            unread.append(f"{wfid} ({type(e).__name__})")
            continue
        if len(pk):                                # the pairs to expect do not depend on what was written
            pk_parts.append(pk)
        if len(one):                               # frames without rows would spoil the column types
            wa_parts.append(one)
    pk = pd.concat(pk_parts, ignore_index=True) if pk_parts else pd.DataFrame()
    wa = pd.concat(wa_parts, ignore_index=True) if wa_parts else pd.DataFrame()
    return pk, wa, missing, unread, csvs


def check_day(picks: str, out: str, year: int, jday: int, max_no_waveform: float = 0.02,
              strict: bool = False) -> int:
    r = Report()
    pk, wa, missing, unread, csvs = read_day(picks, out, year, jday)
    done = os.path.exists(os.path.join(out, f"{year:04d}", f"{jday:03d}", ".done"))
    sys.stdout.write(f"day {year:04d}/{jday:03d}: {len(csvs)} pick CSVs\n")
    if not csvs:
        r.line(None, "files", "no pick CSVs: nothing to check")
        return finish(r)
    r.line(bool(csvs) and not missing and not unread and done, "files",
           f"{len(csvs) - len(missing)} of {len(csvs)} output files, .done {'present' if done else 'missing'}"
           + (f", first missing: {missing[:3]}" if missing else "")
           + (f", pick CSV or output file not readable: {unread[:3]}" if unread else ""))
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
    reach = ~wa.note.isin(["no waveform", "no station file"])
    share = float(has[reach].mean()) if reach.any() else 0.0
    empty = ~has & wa.WA0_Z_pk.isna()                # no component at all: such a row must say why
    r.line(share >= MIN_MEASURED_SHARE and not (empty & wa.note.isna()).any(), "measured",
           f"{share:.1%} of the pairs of instruments with a waveform and a station file have an amplitude "
           f"(limit {MIN_MEASURED_SHARE:.0%}); empty rows without a note: {int((empty & wa.note.isna()).sum())}")
    trouble = wa.note.fillna("").str.startswith("failed") | wa.note.fillna("").str.startswith("read error")
    failed = trouble & ~has                          # a row with an amplitude was measured, its note is a warning
    r.line(bool(failed.mean() < 0.01), "measured", f"failed instruments: {wa.id[failed].nunique()} "
           f"({failed.mean():.2%} of pairs without an amplitude, limit 1 %)")
    kept = trouble & has
    r.line(None, "measured", f"instruments in trouble whose rows were kept with the reason in note: "
           f"{wa.id[kept].nunique()} ({kept.mean():.2%} of pairs)")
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
    x = ratio[clear & at_100].dropna()
    if len(x) >= MIN_CLEAR:
        judged += 1
        med = float(x.median())
        r.line(MEDIAN_RANGE[0] <= med <= MEDIAN_RANGE[1], "agreement", f"  all codes: {len(x)} clear readings, "
               f"median {med:+.3f} (limits {MEDIAN_RANGE[0]:+.2f} to {MEDIAN_RANGE[1]:+.2f})")
        far = float(((x < FAR_RANGE[0]) | (x > FAR_RANGE[1])).mean())
        r.line(far < FAR_SHARE, "agreement", f"  all codes: {far:.1%} of the clear readings outside "
               f"{FAR_RANGE[0]:+.2f} to {FAR_RANGE[1]:+.2f} (limit {FAR_SHARE:.0%})")
    by_inst = ratio[clear & at_100].dropna().groupby(wa.id).agg(["median", "size"])
    by_inst = by_inst[by_inst["size"] >= MIN_ONE]
    off = by_inst[(by_inst["median"] < ONE_RANGE[0]) | (by_inst["median"] > ONE_RANGE[1])]
    if len(by_inst):
        r.line(not (len(off) > 1 and len(off) > 0.1 * len(by_inst)), "agreement",
               f"  by instrument: {len(off)} of {len(by_inst)} with {MIN_ONE} or more clear readings have a median "
               f"outside {ONE_RANGE[0]:+.2f} to {ONE_RANGE[1]:+.2f} (limit: one, or a tenth)"
               + (f"; first: {off['median'].round(3).head(3).to_dict()}" if len(off) else ""))
    r.line(True if judged else (False if strict else None), "agreement",
           "judged" if judged else f"only {len(x)} clear readings at 100 Hz in the day, the agreement is NOT judged"
           + (" (--strict: take a day with more quakes)" if strict else ""))

    both = np.isfinite(new) & (old > 0)
    low = both & (new < COLLAPSE * old)
    hour = pd.to_numeric(wa.p_time.str.slice(11, 13), errors="coerce")
    in_hour = low[both].groupby(hour[both]).agg(["mean", "size", "sum"]) if both.any() else pd.DataFrame()
    by_hour = (in_hour["mean"][(in_hour["size"] >= MIN_HOUR) & (in_hour["sum"] >= 3)] if len(in_hour)
               else pd.Series(dtype=float))
    worst = float(by_hour.max()) if len(by_hour) else 0.0
    share = float(low.sum() / max(1, both.sum()))
    r.line(share < 0.01 and worst < 0.05, "collapse", f"new amplitude below a tenth of the old one in {int(low.sum())} "
           f"pairs ({share:.2%}, limit 1 %); worst hour {int(by_hour.idxmax()) if len(by_hour) else '-'} with "
           f"{worst:.1%} (limit 5 %, hours with {MIN_HOUR} pairs or more and three such pairs)")

    c = wa[clear & (wa.sp_s < NEAR_SP_S)]            # far quakes peak later after S (2.7 to 4.4 s at S-P above 10 s)
    if len(c) >= MIN_CLEAR:
        after_s = c.tpk_WA10 - c.sp_s
        med, early, before_p = float(after_s.median()), float((after_s < -0.5).mean()), float((c.tpk_WA10 < 0).mean())
        r.line(bool(0.1 <= med <= 3.0 and early < 0.05 and before_p < 0.01), "timing",
               f"largest peak a median {med:.2f} s after S (0.1 to 3, S-P below {NEAR_SP_S:g} s); more than 0.5 s before S in {early:.1%} "
               f"(limit 5 %); before P in {before_p:.1%} (limit 1 %)")
    else:
        r.line(None, "timing", f"only {len(c)} clear readings with S-P below {NEAR_SP_S:g} s, not judged")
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
    r.line(1.2 < sig_over_noise < 8.0, "sanity", f"median peak / noise peak in the 1 Hz band {sig_over_noise:.2f} (1.2 to 8)")
    r.line(0.7 <= swing <= 1.0, "sanity", f"median swing / peak {swing:.2f} (0.7 to 1.0)")
    r.line(0.5 <= blocks <= 1.0, "sanity", f"median block noise / noise peak {blocks:.2f} (0.5 to 1.0)")
    r.line(0.05 <= period <= 2.0, "sanity", f"median period of the largest swing {period:.2f} s (0.05 to 2)")
    r.line(full_noise > 0.9, "sanity", f"pairs with all {W.N_BLOCKS} noise blocks {full_noise:.1%} (above 90 %)")
    r.line(gaps < 0.1, "sanity", f"pairs with a gap in the amplitude window {gaps:.2%} (below 10 %)")
    with_n, with_z = float(m.WA0_N_pk.notna().mean()), float(m.WA0_Z_pk.notna().mean())
    r.line(with_n > 0.8 and with_z > 0.8, "sanity", f"pairs with an N amplitude {with_n:.1%}, with a Z amplitude "
           f"{with_z:.1%} (above 80 %)")
    z_e, n_e = float((m.WA10_Z_pk / m.WA10_E_pk).median()), float((m.WA10_N_pk / m.WA10_E_pk).median())
    r.line(0.3 <= z_e <= 1.5 and 0.6 <= n_e <= 1.6, "sanity", f"median peak of Z / E {z_e:.2f} (0.3 to 1.5), of N / E "
           f"{n_e:.2f} (0.6 to 1.6)")
    band = float((m.WA10_E_pk / m.WA0_E_pk).median())
    narrow = float((m.WA40_E_pk / m.WA10_E_pk).median())
    r.line(0.02 <= band <= 1.02 and narrow <= 1.02, "sanity", f"median peak of the 1 Hz band / unfiltered {band:.2f} "
           f"(0.02 to 1.02); 4 Hz band / 1 Hz band {narrow:.2f} (at most 1.02)")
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
    ap.add_argument("--strict", action="store_true",
                    help="fail when the day has too few clear readings to judge the agreement (trial days)")
    a = ap.parse_args(argv)
    return check_day(a.picks, a.out, a.year, a.julday, a.max_no_waveform, a.strict)


if __name__ == "__main__":
    sys.exit(main())
