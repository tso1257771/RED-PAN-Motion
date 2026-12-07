"""The day tool for Wood-Anderson amplitudes with noise (scripts/daily/wa_noise_daily.py)."""
import importlib.util
import os
import shutil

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
    code, _ = _run(tree, "--max-missing", "1")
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


def test_flat_spans_cuts_out_long_runs_of_one_value_only():
    x = np.random.default_rng(0).normal(0, 50, 1000)
    x[100:105] = 0
    x[400:600] = 4321.0
    tr = Trace(x)
    tr.stats.sampling_rate = 100.0
    spans = D.flat_spans(tr)
    assert len(spans) == 2
    assert spans[0][1] - tr.stats.starttime == pytest.approx(3.99) and spans[1][0] - tr.stats.starttime == 6.0


def test_a_stuck_value_is_not_recorded_data(tree):
    _write_day(str(tree / "sac"), DAY, quakes=((600.0, 2e5), (900.0, 2e5)))
    sub = tree / "sac" / "2020.002"
    for f in sub.iterdir():
        tr = obspy.read(str(f))[0]
        tr.data[59000:61500] = 4321.0                          # 590 s to 615 s
        tr.write(str(f), format="SAC")
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert df.gap_sig_E[0] == 1.0 and np.isnan(df.WA10_E_pk[0]) and df.WA10_E_pk[1] > 0


def test_day_files_that_run_past_midnight_do_not_spoil_each_other(tree):
    _write_day(str(tree / "sac"), DAY, seconds=600.0, quakes=((20.0, 2e5),))
    _write_day(str(tree / "sac"), DAY - 86400, seconds=300.0, start=86100.0, quakes=())
    _write_picks(str(tree / "picks"), [DAY + 20.0])
    _, plain = _run(tree)
    for name in ("sac", "out"):
        for root, _, files in os.walk(tree / name, topdown=False):
            for f in files:
                os.remove(os.path.join(root, f))
    # the same two days, but each file runs 10 minutes into the other day with other data there
    _write_day(str(tree / "sac"), DAY, seconds=1200.0, start=-600.0, quakes=((20.0, 2e5), (-100.0, 5e6)))
    _write_day(str(tree / "sac"), DAY - 86400, seconds=900.0, start=86100.0, quakes=((86420.0, 5e6),))
    _, over = _run(tree)
    assert over.gap_sig_E[0] == 0.0 and over.gap_noise_E[0] == 0.0 and over.noise_blocks_E[0] == 12
    assert over.WA10_E_pk[0] == pytest.approx(plain.WA10_E_pk[0], rel=0.02)
    assert over.WA10_E_nbpk[0] == pytest.approx(plain.WA10_E_nbpk[0], rel=0.25)


def test_two_pieces_of_one_file_that_overlap_are_marked(tree):
    _write_day(str(tree / "sac"), DAY)
    sub = tree / "sac" / "2020.002"
    for f in list(sub.iterdir()):
        tr = obspy.read(str(f))[0]
        a = tr.copy().trim(tr.stats.starttime, DAY + 610.0)
        b = tr.copy().trim(DAY + 605.0, tr.stats.endtime)
        b.data = b.data + 3000.0
        os.remove(f)
        obspy.Stream([a, b]).write(str(f)[:-4] + ".mseed", format="MSEED")
        os.rename(str(f)[:-4] + ".mseed", f)
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert 0.2 < df.gap_sig_E[0] < 0.6 and df.gap_sig_E[1] == 0.0


def test_a_waveform_file_that_cannot_be_read_leaves_the_instrument_for_the_next_run(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    _write_day(str(tree / "sac"), DAY, comps="E", quakes=())    # second instrument, then damaged
    sub = tree / "sac" / "2020.002"
    for comp in "ENZ":
        with open(sub / f"GR.WET.HH{comp}.--.2020.002.sac", "wb") as f:
            f.write(b"not a waveform file")
    _write_picks(str(tree / "picks"), [P1], wfid="GR.WET..HH")
    shutil.copy(tree / "xml" / "GR.FUR.xml", tree / "xml" / "GR.WET.xml")
    code, df = _run(tree)
    day_dir = tree / "out" / "2020" / "002"
    assert code == 1 and len(df) == 2 and not (day_dir / "wa_GR.WET..HH.csv.gz").exists()
    assert not (day_dir / ".done").exists() and "GR.WET..HH read error" in (day_dir / "failed.txt").read_text()
    code, _ = _run(tree, "--keep-failed")
    kept = pd.read_csv(day_dir / "wa_GR.WET..HH.csv.gz")
    assert code == 0 and kept.note[0].startswith("read error") and (day_dir / ".done").exists()
    assert "wa_noise_1" in (day_dir / "run_info.txt").read_text()


def test_a_pick_file_that_cannot_be_read_does_not_stop_the_other_instruments(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    with open(tree / "picks" / "2020" / "002" / "picks_GR.AAA..HH.csv", "w"):
        pass                                                   # a file of zero bytes, sorted first
    code, df = _run(tree)
    assert code == 1 and len(df) == 2 and not (tree / "out" / "2020" / "002" / ".done").exists()


def test_a_station_folder_without_the_station_files_stops_the_day(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    os.remove(tree / "xml" / "GR.FUR.xml")
    code, df = _run(tree)
    assert code == 2 and df is None and not (tree / "out" / "2020").exists()


def test_flat_run_length_grows_for_a_coarse_record():
    rng = np.random.default_rng(0)
    fine = np.diff(np.round(rng.normal(0, 50, 100000))) == 0
    coarse = np.diff(np.round(rng.normal(0, 0.15, 100000))) == 0
    assert D.flat_run_length(fine, 100.0) == 100
    assert D.flat_run_length(coarse, 100.0) > 1000


def test_a_coarse_record_keeps_its_noise(tree):
    _write_day(str(tree / "sac"), DAY)
    sub = tree / "sac" / "2020.002"
    rng = np.random.default_rng(5)
    for f in sub.iterdir():
        tr = obspy.read(str(f))[0]
        quake = tr.data - np.median(tr.data)
        quiet = np.abs(quake) < 400                             # outside the quakes: noise of 0.15 count
        tr.data = np.where(quiet, np.round(rng.normal(0, 0.15, tr.stats.npts)), np.round(quake)).astype(np.float32)
        tr.write(str(f), format="SAC")
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.noise_blocks_E == 12).all() and (df.gap_noise_E == 0).all() and (df.gap_sig_E == 0).all()


def test_files_at_50_hz_keep_a_10_hz_amplitude(tree):
    for fs in (100.0, 50.0):
        sub = tree / "sac" / "2020.002"
        if sub.exists():
            shutil.rmtree(sub)
            shutil.rmtree(tree / "out" / "2020")
        os.makedirs(sub)
        t = np.arange(int(1500 * fs)) / fs
        rng = np.random.default_rng(2)
        for comp in "ENZ":
            x = rng.normal(0, 20, len(t)) + 2e5 * np.sin(2 * np.pi * 10.0 * t) * np.exp(-((t - 604.5) / 2.0) ** 2)
            tr = Trace(x.astype(np.float32))
            tr.stats.update(dict(network="GR", station="FUR", channel=f"HH{comp}", sampling_rate=fs, starttime=DAY))
            tr.write(str(sub / f"GR.FUR.HH{comp}.--.2020.002.sac"), format="SAC")
        _write_picks(str(tree / "picks"), [P1])
        _, df = _run(tree)
        if fs == 100.0:
            ref = df.WA0_E_pk[0]
    assert df.fs_orig[0] == 50.0 and df.WA0_E_pk[0] == pytest.approx(ref, rel=0.03)


def test_a_neighbour_day_with_another_network_code_does_not_remove_the_day(tree):
    _write_day(str(tree / "sac"), DAY, seconds=600.0, quakes=((20.0, 2e5), (300.0, 2e5)))
    _write_day(str(tree / "sac"), DAY - 86400, seconds=300.0, start=86100.0, quakes=())
    for f in (tree / "sac" / "2020.001").iterdir():
        tr = obspy.read(str(f))[0]
        tr.stats.network = "XX"
        tr.write(str(f), format="SAC")
    _write_picks(str(tree / "picks"), [DAY + 20.0, DAY + 300.0])
    _, df = _run(tree)
    assert (df.WA10_E_pk > 0).all() and df.noise_blocks_E[0] == 12


def test_many_instruments_without_a_waveform_do_not_finish_the_day(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    _write_picks(str(tree / "picks"), [P1], wfid="GR.WET..HH")
    code, df = _run(tree)
    day_dir = tree / "out" / "2020" / "002"
    assert code == 1 and len(df) == 2 and not (day_dir / "wa_GR.WET..HH.csv.gz").exists()
    assert not (day_dir / ".done").exists() and "GR.WET..HH no waveform file" in (day_dir / "failed.txt").read_text()
    code, _ = _run(tree, "--max-missing", "1")
    assert code == 0 and (day_dir / ".done").exists()
    assert pd.read_csv(day_dir / "wa_GR.WET..HH.csv.gz").note[0] == "no waveform"


def test_a_data_fault_that_repeats_lets_the_day_finish(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    monkeypatch.setattr(D.W, "measure_pair", lambda *a, **k: 1 / 0)
    code, df = _run(tree)
    assert code == 0 and df.note[0].startswith("failed (ZeroDivisionError") and (tree / "out/2020/002/.done").exists()
