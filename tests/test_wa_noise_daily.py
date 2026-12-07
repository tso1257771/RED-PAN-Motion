"""The day tool for Wood-Anderson amplitudes with noise (scripts/daily/wa_noise_daily.py)."""
import importlib.util
import os

import numpy as np
import obspy
import pandas as pd
import pytest
from obspy import Trace, UTCDateTime

from redpan_motion import wa_noise as W

_spec = importlib.util.spec_from_file_location(
    "wa_noise_daily", os.path.join(os.path.dirname(__file__), "..", "scripts", "daily", "wa_noise_daily.py"))
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

DAY = UTCDateTime(2020, 1, 2)
P1, P2 = DAY + 600.0, DAY + 900.0


def _burst(t, onset, freq, amp, decay=3.0):
    x = np.zeros(len(t))
    m = t >= onset
    x[m] = amp * np.exp(-(t[m] - onset) / decay) * np.sin(2 * np.pi * freq * (t[m] - onset))
    return x


def _write_day(folder, day, fs=100.0, seconds=1500.0, start=0.0, zero_fill=None, offset=5000.0, comps="ENZ",
               quakes=((600.0, 2e5), (900.0, 2e5))):
    """SAC files of one instrument GR.FUR..HH in the sacday layout, with a quake at each (P second, size)."""
    sub = os.path.join(folder, f"{day.year:04d}.{day.julday:03d}")
    os.makedirs(sub, exist_ok=True)
    t = start + np.arange(int(seconds * fs)) / fs
    rng = np.random.default_rng(1)
    for comp in comps:
        x = rng.normal(0, 200, len(t)) + offset
        for p, amp in quakes:
            x += _burst(t, p, 8.0, 0.3 * amp, 1.0) + _burst(t, p + 4.0, 3.0, amp)
        if zero_fill:
            x[(t >= zero_fill[0]) & (t < zero_fill[1])] = 0.0
        tr = Trace(np.round(x).astype(np.float32))
        tr.stats.update(dict(network="GR", station="FUR", location="", channel=f"HH{comp}", sampling_rate=fs,
                             starttime=day + start))
        tr.write(os.path.join(sub, f"GR.FUR.HH{comp}.--.{day.year:04d}.{day.julday:03d}.sac"), format="SAC")


def _write_picks(root, pairs, wfid="GR.FUR..HH", day=DAY):
    sub = os.path.join(root, f"{day.year:04d}", f"{day.julday:03d}")
    os.makedirs(sub, exist_ok=True)
    rows = []
    for k, p in enumerate(pairs):
        for phase, t in (("p", p), ("s", p + 4.0)):
            rows.append(dict(id=wfid, timestamp=str(t)[:24], prob=0.9, type=phase, pick_idx=k))
    pd.DataFrame(rows, columns=["id", "timestamp", "prob", "type", "pick_idx"]).to_csv(
        os.path.join(sub, f"picks_{wfid}.csv"), index=False)


@pytest.fixture()
def tree(tmp_path):
    xml = tmp_path / "xml"
    xml.mkdir()
    obspy.read_inventory().select(station="FUR").write(str(xml / "GR.FUR.xml"), format="STATIONXML")
    for name in ("sac", "picks", "out"):
        (tmp_path / name).mkdir()
    return tmp_path


def _run(tree, *extra):
    code = D.main(["-y", "2020", "-j", "2", "--picks", str(tree / "picks"), "--datadir", str(tree / "sac"),
                   "--layout", "sacday", "--xml-dir", str(tree / "xml"), "--out", str(tree / "out"), *extra])
    f = tree / "out" / "2020" / "002" / "wa_GR.FUR..HH.csv.gz"
    return code, (pd.read_csv(f, dtype={"id": str}, keep_default_na=True) if f.exists() else None)


def test_every_pair_of_the_pick_file_gets_a_measured_row(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    code, df = _run(tree)
    assert code == 0 and list(df.columns) == W.COLUMNS and len(df) == 2
    assert list(df.pick_idx) == [0, 1] and df.p_time[0] == str(P1)[:24] and df.id[0] == "GR.FUR..HH"
    assert (df.WA10_E_pk > 20 * df.WA10_E_npk).all() and (df.fs_orig == 100.0).all()
    assert df.next_p_s[0] == 300.0 and df.prev_p_s[1] == 300.0 and df.note.isna().all()
    assert df.raw_max_E[0] == int(df.raw_max_E[0]) and df.raw_max_E[0] > 5000
    assert (tree / "out" / "2020" / "002" / ".done").exists()


def test_a_zero_filled_gap_in_a_resampled_record_is_marked_and_does_not_make_an_amplitude(tree):
    _write_day(str(tree / "sac"), DAY, fs=50.0, quakes=((600.0, 0.0), (900.0, 0.0)), zero_fill=(602.0, 608.0))
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.fs_orig == 50.0).all()
    assert df.gap_sig_E[0] > 0.4 and df.gap_sig_E[1] == 0.0
    assert df.WA0_E_pk[0] < 3 * df.WA0_E_pk[1]                 # the step to zero is not read as a quake


def test_short_runs_of_zeros_in_quiet_data_are_not_gaps(tree):
    _write_day(str(tree / "sac"), DAY, offset=0.0, quakes=((600.0, 3.0), (900.0, 3.0)))
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.gap_sig_E == 0.0).all() and (df.noise_blocks_E == 12).all()


def test_a_pick_at_the_start_of_the_day_uses_the_day_before(tree):
    _write_day(str(tree / "sac"), DAY, seconds=600.0, quakes=((20.0, 2e5),))
    _write_day(str(tree / "sac"), DAY - 86400, seconds=300.0, start=86100.0, quakes=())
    _write_picks(str(tree / "picks"), [DAY + 20.0])
    _, df = _run(tree)
    assert df.noise_blocks_E[0] == 12 and df.gap_noise_E[0] == 0.0 and np.isfinite(df.WA10_E_nbpk[0])


def test_without_the_day_before_the_noise_is_marked_as_missing(tree):
    _write_day(str(tree / "sac"), DAY, seconds=600.0, quakes=((20.0, 2e5),))
    _write_picks(str(tree / "picks"), [DAY + 20.0])
    _, df = _run(tree)
    assert df.noise_blocks_E[0] == 3 and df.WA10_E_pk[0] > 0   # 15 s of record before the noise gap


def test_a_missing_vertical_keeps_the_horizontals(tree):
    _write_day(str(tree / "sac"), DAY, comps="EN")
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.WA10_E_pk > 0).all() and df.WA10_Z_pk.isna().all() and (df.gap_sig_Z == 1.0).all()


def test_an_instrument_without_waveform_gets_rows_with_the_reason(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    _write_picks(str(tree / "picks"), [P1], wfid="GR.WET..HH")
    code, _ = _run(tree)
    other = pd.read_csv(tree / "out" / "2020" / "002" / "wa_GR.WET..HH.csv.gz")
    assert code == 0 and len(other) == 1 and other.note[0] == "no waveform" and np.isnan(other.WA10_E_pk[0])


def test_a_pick_outside_the_data_gets_a_row_without_amplitude(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, DAY + 5000.0])
    _, df = _run(tree)
    assert df.WA10_E_pk[0] > 0 and np.isnan(df.WA10_E_pk[1]) and df.gap_sig_E[1] == 1.0
    assert df.note[1] == "no data in the window or no response"


def test_nothing_is_written_when_a_folder_is_missing_or_no_waveform_is_found(tree):
    _write_picks(str(tree / "picks"), [P1])
    code, df = _run(tree)                                      # the waveform folder is empty
    assert code == 2 and df is None and not (tree / "out" / "2020").exists()
    os.rmdir(tree / "sac")
    assert _run(tree)[0] == 2


def test_a_second_run_skips_finished_instruments(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    _run(tree)
    f = tree / "out" / "2020" / "002" / "wa_GR.FUR..HH.csv.gz"
    stamp = f.stat().st_mtime_ns
    _run(tree)
    assert f.stat().st_mtime_ns == stamp


def test_a_pick_file_that_uses_a_pick_idx_twice_is_reported_as_failed(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    csv = tree / "picks" / "2020" / "002" / "picks_GR.FUR..HH.csv"
    pk = pd.read_csv(csv, dtype=str)
    pk["pick_idx"] = "0"
    pk.to_csv(csv, index=False)
    with pytest.raises(ValueError):
        D.read_pairs(str(csv))


def test_zero_spans_cuts_out_long_runs_of_zeros_only():
    x = np.ones(1000)
    x[100:105] = 0
    x[400:600] = 0
    tr = Trace(x)
    tr.stats.sampling_rate = 100.0
    spans = D.zero_spans(tr)
    assert len(spans) == 2
    assert spans[0][1] - tr.stats.starttime == pytest.approx(3.99) and spans[1][0] - tr.stats.starttime == 6.0
