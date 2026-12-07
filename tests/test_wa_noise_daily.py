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
    assert df.note[1] == "no data in the window"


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
    assert code == 3 and len(df) == 2 and not (day_dir / "wa_GR.WET..HH.csv.gz").exists()
    assert not (day_dir / ".done").exists() and "GR.WET..HH read error" in (day_dir / "failed.txt").read_text()
    code, _ = _run(tree, "--keep-failed")
    kept = pd.read_csv(day_dir / "wa_GR.WET..HH.csv.gz")
    assert code == 0 and kept.note[0].startswith("read error") and (day_dir / ".done").exists()
    assert "wa_noise_2" in (day_dir / "run_info.txt").read_text()


def test_a_pick_file_that_cannot_be_read_does_not_stop_the_other_instruments(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    with open(tree / "picks" / "2020" / "002" / "picks_GR.AAA..HH.csv", "w"):
        pass                                                   # a file of zero bytes, sorted first
    code, df = _run(tree)
    assert code == 3 and len(df) == 2 and not (tree / "out" / "2020" / "002" / ".done").exists()


def test_a_station_folder_without_the_station_files_stops_the_day(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    os.remove(tree / "xml" / "GR.FUR.xml")
    code, df = _run(tree)
    assert code == 2 and df is None and not (tree / "out" / "2020").exists()


def test_a_coarse_record_is_data_and_a_dead_stretch_of_an_ordinary_record_is_not():
    rng = np.random.default_rng(0)
    n = 360000
    for x in (np.round(rng.normal(0.3, 0.15, n)), 4.0 * np.round(rng.normal(0.3, 0.15, n)),
              np.round(0.2 * rng.normal(0, 1, n) + 3 * np.sin(np.arange(n) / 50000.0))):    # the last one drifts
        assert (np.diff(x) == 0).mean() > 0.75 and not D.not_recorded(x, 100.0).any()
    x = np.round(rng.normal(0.3, 0.15, n))
    x[100000:113000] = x[99999]                                    # 130 s on one value
    assert D.not_recorded(x, 100.0)[100000:113000].all()
    x = np.round(rng.normal(0, 50, n))
    x[200000:200150] = x[199999]                                   # stuck for 1.5 s
    x[300000:] = 0.0                                               # and dead to the end
    bad = D.not_recorded(x, 100.0)
    assert bad[200000:200150].all() and bad[300000:].all() and bad.sum() <= 60152


def test_a_coarse_record_keeps_its_noise(tree):
    _write_day(str(tree / "sac"), DAY)
    sub = tree / "sac" / "2020.002"
    rng = np.random.default_rng(5)
    for f in sub.iterdir():
        tr = obspy.read(str(f))[0]
        quake = (tr.data - np.median(tr.data)) / 1000.0            # quakes of 200 counts on noise of 0.2 count
        tr.data = np.round(quake + rng.normal(0, 0.05, tr.stats.npts)).astype(np.float32)
        tr.write(str(f), format="SAC")
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.noise_blocks_E == 12).all() and (df.gap_noise_E == 0).all() and (df.gap_sig_E == 0).all()
    assert (df.WA10_E_pk > 20 * df.WA10_E_nbpk).all()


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


def test_a_dropout_to_zero_shorter_than_a_second_is_not_read_as_a_pulse(tree):
    _write_day(str(tree / "sac"), DAY, offset=50000.0)
    _write_picks(str(tree / "picks"), [P1, P2])
    _, clean = _run(tree)
    shutil.rmtree(tree / "out" / "2020")
    for f in (tree / "sac" / "2020.002").iterdir():
        tr = obspy.read(str(f))[0]
        tr.data[60900] = 0.0                                    # one sample, 5 s after the first S
        tr.data[90850:90900] = 0.0                              # half a second, after the second S
        tr.write(str(f), format="SAC")
    _, df = _run(tree)
    assert np.allclose(df.WA0_E_pk, clean.WA0_E_pk, rtol=0.02) and (df.gap_sig_E > 0).all()


def test_zeros_of_a_record_around_zero_are_data():
    x = np.round(np.random.default_rng(0).normal(0, 3, 20000))
    assert (x == 0).sum() > 1000 and not D.not_recorded(x, 100.0).any()


@pytest.mark.parametrize("fs, freqs", [(200.0, (2.0, 8.0, 20.0)), (40.0, (2.0, 8.0)), (50.0, (2.0, 10.0)),
                                        (20.0, (2.0, 5.0)), (250.0, (2.0, 8.0))])
def test_resampling_keeps_amplitude_and_time_for_any_length(fs, freqs):
    for npts in (int(3000 * fs), int(3000 * fs) + 1, int(3000 * fs) + 3):
        t = np.arange(npts) / fs
        for freq in freqs:
            tr = Trace((1000.0 * np.sin(2 * np.pi * freq * t) + 7000.0).astype(np.float64))
            tr.stats.sampling_rate = fs
            D.to_grid_rate(tr)
            t100 = np.arange(tr.stats.npts) / 100.0
            true = 1000.0 * np.sin(2 * np.pi * freq * t100) + 7000.0
            assert tr.stats.sampling_rate == 100.0 and abs(tr.stats.npts - npts * 100.0 / fs) <= 1
            inside = (t100 >= 0.25) & (t100 <= t100[-1] - 0.25)
            assert np.abs(tr.data - true)[inside].max() < 15.0 + 7.0, (fs, npts, freq)     # 1.5 % of the amplitude, 0.1 % of the level


def test_resampling_a_step_of_the_level_does_not_reach_the_ends():
    fs = 50.0
    t = np.arange(int(4000 * fs)) / fs
    x = 400.0 * np.sin(2 * np.pi * 3.0 * t) + np.where(t > 2000.0, 20000.0, 0.0)
    tr = Trace(x)
    tr.stats.sampling_rate = fs
    D.to_grid_rate(tr)
    t100 = np.arange(tr.stats.npts) / 100.0
    true = 400.0 * np.sin(2 * np.pi * 3.0 * t100) + np.where(t100 > 2000.0, 20000.0, 0.0)
    far = (np.abs(t100 - 2000.0) > 1.0) & (t100 >= 0.25) & (t100 <= t100[-1] - 0.25)
    assert np.abs(tr.data - true)[far].max() < 8.0 + 0.001 * 20000.0        # 2 % of the signal, 0.1 % of the level


def test_a_piece_that_repeats_another_is_not_a_fault(tree):
    _write_day(str(tree / "sac"), DAY)
    sub = tree / "sac" / "2020.002"
    for f in list(sub.iterdir()):
        tr = obspy.read(str(f))[0]
        again = tr.slice(DAY + 500.0, DAY + 1000.0)             # the same samples a second time
        obspy.Stream([tr, again]).write(str(f) + ".mseed", format="MSEED")
        os.remove(f)
        os.rename(str(f) + ".mseed", f)
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert (df.gap_sig_E == 0).all() and (df.gap_noise_E == 0).all() and df.WA0_E_pk.notna().all()


def test_a_station_file_that_cannot_be_read_is_a_read_error(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    good = (tree / "xml" / "GR.FUR.xml").read_bytes()
    (tree / "xml" / "GR.FUR.xml").write_bytes(good[:len(good) // 2])
    D._INV.clear()
    code, df = _run(tree)
    assert code == 3 and df is None and not (tree / "out" / "2020" / "002" / ".done").exists()
    D._INV.clear()
    (tree / "xml" / "GR.FUR.xml").write_bytes(good)
    code, df = _run(tree)
    assert code == 0 and df.WA0_E_pk.notna().all()


def test_an_output_file_of_zero_bytes_is_made_again(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    day_dir = tree / "out" / "2020" / "002"
    os.makedirs(day_dir)
    (day_dir / "wa_GR.FUR..HH.csv.gz").write_bytes(b"")
    (day_dir / "wa_GR.OLD..HH.csv.gz.tmp.123").write_bytes(b"left over")
    code, df = _run(tree)
    assert code == 0 and len(df) == 2 and not (day_dir / "wa_GR.OLD..HH.csv.gz.tmp.123").exists()


def test_a_waveform_file_cut_short_is_read_again_and_kept_on_request(tree):
    _write_day(str(tree / "sac"), DAY, seconds=700.0)           # the picks say there were data until 1300 s
    _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0])
    code, df = _run(tree)
    day_dir = tree / "out" / "2020" / "002"
    assert code == 3 and df is None and "3 of 4 pairs" in (day_dir / "failed.txt").read_text()
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.WA0_E_pk.notna().sum() == 1 and (df.note == "no data in the window").sum() == 3
    assert df.note[0].startswith("read error (3 of 4 pairs") and (day_dir / ".done").exists()


def test_a_folder_that_cannot_be_listed_does_not_pass_for_an_empty_one(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    real = os.listdir

    def listdir(folder):
        if str(folder).endswith("2020.002") and "sac" in str(folder):
            raise OSError(5, "Input/output error")
        return real(folder)

    monkeypatch.setattr(D.os, "listdir", listdir)
    code, df = _run(tree)
    assert code == 1 and df is None and not (tree / "out" / "2020" / "002").exists()


def test_running_out_of_memory_is_not_a_fault_of_the_data(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])

    def no_memory(*a, **k):
        raise MemoryError("unable to allocate")

    monkeypatch.setattr(D, "load_day", no_memory)
    code, df = _run(tree)
    assert code == 3 and df is None


def test_many_read_errors_are_not_kept_even_on_request(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    for sta in ("AAA", "BBB", "CCC"):
        _write_picks(str(tree / "picks"), [P1], wfid=f"GR.{sta}..HH")
        shutil.copy(tree / "xml" / "GR.FUR.xml", tree / "xml" / f"GR.{sta}.xml")
        for comp in "ENZ":
            (tree / "sac" / "2020.002" / f"GR.{sta}.HH{comp}.--.2020.002.sac").write_bytes(b"not a waveform file")
    code, df = _run(tree, "--keep-failed", "--max-missing", "1")
    day_dir = tree / "out" / "2020" / "002"
    assert code == 1 and len(df) == 2 and not (day_dir / ".done").exists()
    assert sorted(f.name for f in day_dir.glob("wa_*")) == ["wa_GR.FUR..HH.csv.gz"]


def _copy_instrument(tree, sta, seconds=None):
    """A second instrument GR.<sta>..HH with the files of GR.FUR (cut to ``seconds`` when given), picks apart."""
    sub = tree / "sac" / "2020.002"
    for comp in "ENZ":
        tr = obspy.read(str(sub / f"GR.FUR.HH{comp}.--.2020.002.sac"))[0]
        if seconds:
            tr.trim(tr.stats.starttime, tr.stats.starttime + seconds)
        tr.write(str(sub / f"GR.{sta}.HH{comp}.--.2020.002.sac"), format="SAC")
    inv = obspy.read_inventory(str(tree / "xml" / "GR.FUR.xml"))
    inv[0][0].code = sta
    inv.write(str(tree / "xml" / f"GR.{sta}.xml"), format="STATIONXML")
    D._INV.pop(("GR", sta), None)                                 # the station files read by an earlier test


def test_many_instruments_cut_short_do_not_finish_the_day_in_the_second_pass(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    for sta in ("AAA", "BBB", "CCC"):
        _copy_instrument(tree, sta, seconds=700.0)
        _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0], wfid=f"GR.{sta}..HH")
    day_dir = tree / "out" / "2020" / "002"
    for extra in ((), ("--keep-failed",), ("--keep-failed",)):
        code, df = _run(tree, *extra)
        assert code == 1 and len(df) == 2 and not (day_dir / ".done").exists()
        assert sorted(f.name for f in day_dir.glob("wa_*")) == ["wa_GR.FUR..HH.csv.gz"]


def test_a_few_troubled_instruments_are_kept_in_the_second_pass_and_listed(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    _copy_instrument(tree, "AAA", seconds=700.0)
    _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0], wfid="GR.AAA..HH")
    day_dir = tree / "out" / "2020" / "002"
    code, _ = _run(tree)
    assert code == 3 and not (day_dir / "wa_GR.AAA..HH.csv.gz").exists()
    code, _ = _run(tree, "--keep-failed")
    kept = pd.read_csv(day_dir / "wa_GR.AAA..HH.csv.gz")
    assert code == 0 and (day_dir / ".done").exists() and not list(day_dir.glob("*.unsure"))
    assert kept.WA0_E_pk.notna().sum() == 1 and (kept.note.dropna() == "no data in the window").sum() == 3
    assert "GR.AAA..HH read error (3 of 4 pairs" in (day_dir / "failed.txt").read_text()


def test_a_small_signal_on_a_large_offset_survives_the_resampling():
    fs = 20.0
    t = np.arange(int(600 * fs)) / fs
    tr = Trace(100.0 * np.sin(2 * np.pi * 2.0 * t) + 1.0e6)
    tr.stats.sampling_rate = fs
    edge = D.to_grid_rate(tr)
    t100 = np.arange(tr.stats.npts) / 100.0
    inside = slice(edge, tr.stats.npts - edge)
    error = tr.data - (100.0 * np.sin(2 * np.pi * 2.0 * t100) + 1.0e6)
    assert edge >= 50 and np.abs(error[inside]).max() < 2.0          # 2 % of the signal, not of the offset


def test_a_rate_that_is_100_hz_but_for_rounding_is_left_alone_and_an_odd_rate_is_refused():
    tr = Trace(np.arange(1000.0))
    tr.stats.sampling_rate = 100.0000022                             # delta 0.01 kept as a 4-byte number
    assert D.to_grid_rate(tr) == 0 and tr.stats.sampling_rate == 100.0 and np.array_equal(tr.data, np.arange(1000.0))
    tr.stats.sampling_rate = 99.99
    with pytest.raises(ValueError):
        D.to_grid_rate(tr)


def _split(tree, pieces, fs=None):
    """Rewrite the day files of GR.FUR as miniSEED made by ``pieces(trace) -> list of traces``."""
    sub = tree / "sac" / "2020.002"
    for f in sorted(sub.glob("GR.FUR.*")):
        tr = obspy.read(str(f))[0]
        tr.data = tr.data.astype(np.float64)
        obspy.Stream(pieces(tr)).write(str(f) + ".mseed", format="MSEED")
        os.remove(f)
        os.rename(str(f) + ".mseed", f)


def test_a_wrong_sample_where_two_pieces_differ_does_not_ring_into_the_noise(tree):
    _write_day(str(tree / "sac"), DAY, fs=50.0)
    _write_picks(str(tree / "picks"), [P1, P2])
    _, plain = _run(tree)
    shutil.rmtree(tree / "out" / "2020")

    def pieces(tr):
        a = tr.copy().trim(tr.stats.starttime, DAY + 585.0)
        b = tr.copy().trim(DAY + 580.0, tr.stats.endtime)
        a.data[-1] = 1.0e7                                           # the piece that is kept ends with a wrong sample
        return [a, b]

    _split(tree, pieces)
    _, df = _run(tree)
    assert 0.1 < df.gap_noise_E[0] < 0.4
    assert df.WA10_E_pk[0] == pytest.approx(plain.WA10_E_pk[0], rel=0.01)
    assert df.WA10_E_npk[0] < 1.5 * plain.WA10_E_npk[0]


def test_a_short_piece_of_zeros_is_not_recorded_data(tree):
    _write_day(str(tree / "sac"), DAY, offset=0.0)

    def pieces(tr):
        a = tr.copy().trim(tr.stats.starttime, DAY + 574.99)
        z = tr.copy().trim(DAY + 575.0, DAY + 589.99)
        b = tr.copy().trim(DAY + 590.0, tr.stats.endtime)
        z.data[:] = 0.0
        return [a, z, b]

    _split(tree, pieces)
    _write_picks(str(tree / "picks"), [P1, P2])
    _, df = _run(tree)
    assert 0.4 < df.gap_noise_E[0] < 0.9 and df.gap_noise_E[1] == 0.0


def test_a_dead_stretch_in_a_record_that_is_dead_for_most_of_the_day_is_marked():
    rng = np.random.default_rng(3)
    x = np.zeros(200000)
    x[:20000] = np.round(rng.normal(0, 30, 20000))
    x[60000:80000] = np.round(rng.normal(0, 30, 20000))             # 40 s and 120 s of zeros around it
    bad = D.not_recorded(x, 100.0)
    assert bad[20000:60000].all() and bad[80000:].all() and not bad[:20000].any()


def test_a_channel_that_changes_its_rate_keeps_the_longer_part(tree):
    _write_day(str(tree / "sac"), DAY)

    def pieces(tr):
        a = tr.copy().trim(tr.stats.starttime, DAY + 999.99)
        b = tr.copy().trim(DAY + 1000.0, tr.stats.endtime)
        b.decimate(2, no_filter=True)
        return [a, b]

    _split(tree, pieces)
    _write_picks(str(tree / "picks"), [P1, P2, DAY + 1200.0])
    code, df = _run(tree)
    assert code == 0 and df.WA0_E_pk.notna().tolist() == [True, True, False]
    assert df.note[2] == "no data in the window" and df.fs_orig[0] == 100.0


def test_a_measurement_that_fails_for_every_pair_does_not_finish_the_day(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0])
    monkeypatch.setattr(D.W, "measure_pair", lambda *a, **k: 1 / 0)
    code, df = _run(tree)
    day_dir = tree / "out" / "2020" / "002"
    assert code == 3 and df is None and not (day_dir / ".done").exists()
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.note.str.startswith("failed (ZeroDivisionError").all()
    assert "4 of 4 pairs" in (day_dir / "failed.txt").read_text()


def test_one_pair_that_fails_keeps_the_other_pairs(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    real = D.W.measure_pair
    calls = []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bad pair")
        return real(*a, **k)

    monkeypatch.setattr(D.W, "measure_pair", once)
    code, df = _run(tree)
    assert code == 0 and df.note[0].startswith("failed (RuntimeError") and df.WA0_E_pk[1] > 0
    assert df.p_time[0] == str(P1)[:24] and np.isnan(df.WA0_E_pk[0])


def test_a_pick_time_that_cannot_be_read_costs_only_its_pair(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    csv = tree / "picks" / "2020" / "002" / "picks_GR.FUR..HH.csv"
    pk = pd.read_csv(csv, dtype=str)
    pk.loc[0, "timestamp"] = "not a time"
    pk.to_csv(csv, index=False)
    code, df = _run(tree)
    assert code == 0 and df.note[0].startswith("not measured") and df.WA0_E_pk[1] > 0


def test_a_neighbour_day_that_cannot_be_read_is_tried_again_and_then_named(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_day(str(tree / "sac"), DAY - 86400, seconds=300.0, start=86100.0, quakes=())
    for f in (tree / "sac" / "2020.001").iterdir():
        f.write_bytes(b"not a waveform file")
    _write_picks(str(tree / "picks"), [DAY + 20.0, P1])
    day_dir = tree / "out" / "2020" / "002"
    code, df = _run(tree)
    assert code == 3 and df is None and "neighbour day" in (day_dir / "failed.txt").read_text()
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.WA0_E_pk.notna().all() and df.noise_blocks_E.tolist() == [3, 12]


def test_a_pick_csv_that_cannot_be_read_is_counted_and_listed_in_the_second_pass(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    (tree / "picks" / "2020" / "002" / "picks_GR.AAA..HH.csv").write_bytes(b"")
    day_dir = tree / "out" / "2020" / "002"
    code, _ = _run(tree)
    assert code == 3 and not (day_dir / "wa_GR.AAA..HH.csv.gz").exists()
    code, _ = _run(tree, "--keep-failed")
    assert code == 0 and len(pd.read_csv(day_dir / "wa_GR.AAA..HH.csv.gz")) == 0
    assert "GR.AAA..HH failed (pick CSV: EmptyDataError" in (day_dir / "failed.txt").read_text()


def test_a_pick_folder_that_cannot_be_listed_is_a_fault_of_the_day(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    real = os.listdir

    def listdir(folder):
        if str(folder).endswith(os.path.join("picks", "2020", "002")):
            raise PermissionError(13, "Permission denied")
        return real(folder)

    monkeypatch.setattr(D.os, "listdir", listdir)
    code, df = _run(tree)
    assert code == 1 and df is None


def test_overwrite_takes_the_done_mark_away_until_the_day_is_finished_again(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    day_dir = tree / "out" / "2020" / "002"
    code, _ = _run(tree)
    assert code == 0 and (day_dir / ".done").exists()
    (day_dir / "wa_GR.OLD..HH.csv.gz.unsure").write_bytes(b"left by a killed run")
    for f in (tree / "sac" / "2020.002").iterdir():
        f.write_bytes(b"not a waveform file")
    code, _ = _run(tree, "--overwrite")
    assert code == 3 and not (day_dir / ".done").exists() and not list(day_dir.glob("*.unsure"))


def test_one_component_that_cannot_be_read_keeps_the_other_two_in_the_second_pass(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    (tree / "sac" / "2020.002" / "GR.FUR.HHE.--.2020.002.sac").write_bytes(b"")
    code, df = _run(tree)
    assert code == 3 and df is None
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.WA0_E_pk.isna().all() and df.WA0_N_pk.notna().all() and df.WA0_Z_pk.notna().all()
    assert df.note.str.startswith("read error (GR.FUR.HHE").all()


def test_a_minseed_file_cut_short_is_a_read_error_and_what_was_read_is_kept_on_request(tree):
    _write_day(str(tree / "sac"), DAY)
    _split(tree, lambda tr: [tr])
    for f in (tree / "sac" / "2020.002").iterdir():
        data = f.read_bytes()
        f.write_bytes(data[:int(0.9 * len(data)) + 100])          # ends inside a record
    _write_picks(str(tree / "picks"), [P1, P2])
    day_dir = tree / "out" / "2020" / "002"
    code, df = _run(tree)
    assert code == 3 and df is None and "cut short" in (day_dir / "failed.txt").read_text()
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.WA0_E_pk.notna().all() and df.note.str.contains("cut short").all()


def test_memory_that_ran_out_is_never_kept(tree, monkeypatch):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])

    def no_memory(*a, **k):
        raise MemoryError("unable to allocate")

    monkeypatch.setattr(D, "load_day", no_memory)
    code, df = _run(tree, "--keep-failed")
    day_dir = tree / "out" / "2020" / "002"
    assert code == 3 and df is None and not (day_dir / ".done").exists() and not list(day_dir.glob("wa_*"))


def test_a_pick_csv_that_is_no_text_does_not_stop_the_day(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    (tree / "picks" / "2020" / "002" / "picks_GR.AAA..HH.csv").write_bytes(bytes(range(128, 256)) * 20)
    code, df = _run(tree, "--max-missing", "1")
    assert code == 3 and len(df) == 2
    code, df = _run(tree, "--keep-failed", "--max-missing", "1")
    assert code == 0 and (tree / "out" / "2020" / "002" / ".done").exists()


def test_a_short_dropout_to_zero_on_a_noisy_accelerometer_is_marked():
    rng = np.random.default_rng(2)
    x = np.round(rng.normal(-1225.0, 55.0, 60000))               # level 33 spreads from zero
    x[30000:30098] = 0.0
    x[40000] = 0.0
    bad = D.not_recorded(x, 100.0)
    assert bad[30000:30098].all() and bad[40000] and bad.sum() == 99


def test_the_limit_of_troubled_instruments_can_be_raised(tree):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    for sta in ("AAA", "BBB", "CCC"):
        _copy_instrument(tree, sta, seconds=700.0)
        _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0], wfid=f"GR.{sta}..HH")
    code, _ = _run(tree, "--keep-failed", "--max-trouble", "1")
    day_dir = tree / "out" / "2020" / "002"
    assert code == 0 and (day_dir / ".done").exists() and len(list(day_dir.glob("wa_*.csv.gz"))) == 4


def test_a_record_that_swings_through_zero_keeps_its_zeros():
    """Strong shaking on a sensor with an offset passes through zero: those samples are data."""
    rng = np.random.default_rng(4)
    t = np.arange(200000) / 100.0
    for freq, amp, offset in ((8.0, 5000.0, 1000.0), (1.0, 3000.0, 300.0), (20.0, 400.0, 30.0), (3.0, 60.0, 30.0)):
        x = np.round(amp * np.sin(2 * np.pi * freq * t) * np.exp(-((t - 1000.0) / 300.0) ** 2) + offset
                     + rng.normal(0, 5, len(t)))
        assert (x == 0).sum() > 3 and not D.not_recorded(x, 100.0).any(), (freq, amp, offset)


def _cut(f, share, extra):
    """Cut a miniSEED file after a whole number of its 4096-byte records plus ``extra`` bytes."""
    data = f.read_bytes()
    assert len(data) % 4096 == 0
    f.write_bytes(data[:(int(share * len(data)) // 4096) * 4096 + extra])


@pytest.mark.parametrize("extra", [60, 3000])
def test_a_miniseed_file_cut_anywhere_inside_a_record_is_cut_short(tree, extra):
    _write_day(str(tree / "sac"), DAY)
    _split(tree, lambda tr: [tr])
    for f in (tree / "sac" / "2020.002").iterdir():
        _cut(f, 0.9, extra)                  # 60: the reader warns in other words; 3000: it says nothing
    _write_picks(str(tree / "picks"), [P1, P2])
    code, df = _run(tree)
    assert code == 3 and df is None and "cut short" in (tree / "out" / "2020" / "002" / "failed.txt").read_text()


def test_one_component_that_ends_early_while_the_others_go_on_is_trouble(tree):
    _write_day(str(tree / "sac"), DAY)
    _split(tree, lambda tr: [tr])
    _cut(tree / "sac" / "2020.002" / "GR.FUR.HHE.--.2020.002.sac", 0.45, 0)    # on a record boundary: no sign
    _write_picks(str(tree / "picks"), [P1, P2, DAY + 1000.0, DAY + 1200.0])
    day_dir = tree / "out" / "2020" / "002"
    code, df = _run(tree)
    assert code == 3 and df is None and "3 of 4 pairs" in (day_dir / "failed.txt").read_text()
    code, df = _run(tree, "--keep-failed")
    assert code == 0 and df.WA0_N_pk.notna().all() and df.WA0_E_pk.notna().sum() == 1
    assert df.note.str.startswith("read error (3 of 4 pairs").all()
    text = (day_dir / "failed.txt").read_text().splitlines()
    assert sum(line.startswith("# run of") for line in text) == 2 and len(text) == 4


def test_a_dead_stretch_that_ends_one_count_from_the_record_is_not_recorded():
    rng = np.random.default_rng(3)
    x = np.round(rng.normal(0, 30, 360000))
    x[100000:100900] = 0.0
    x[99999] = 1.0                                                 # the record enters the zeros from one count
    x[200000:200500] = 0.0
    x[200500] = -1.0                                               # and leaves them by one count
    bad = D.not_recorded(x, 100.0)
    assert bad[100000:100900].all() and bad[200000:200500].all() and bad.sum() < 1500
    assert not D.coarse_near(x, 100.0)(100000, 100899)
    quiet = np.round(rng.normal(0.3, 0.15, 360000))
    assert D.coarse_near(quiet, 100.0)(1000, 1200)
    x[:] = 0.0                                                     # a channel that is dead most of the day
    x[300000:] = np.round(rng.normal(0, 30, 60000))
    assert not D.coarse_near(x, 100.0)(310000, 310100)


def test_a_station_that_is_quiet_for_a_part_of_the_day_keeps_its_quiet_record():
    rng = np.random.default_rng(5)
    n = 6 * 360000
    drift = 3 * np.sin(np.arange(n) / 80000.0)
    noise = np.where(np.arange(n) < 0.3 * n, 0.15, 5.0)            # below one count for 30 % of the time
    x = np.round(drift + noise * rng.normal(0, 1, n))
    bad = D.not_recorded(x, 100.0)
    quiet = slice(0, int(0.3 * n) - 180000)                        # the last half hour of it is near the noisy part
    assert (np.diff(x[quiet]) == 0).mean() > 0.75 and bad[quiet].mean() < 0.001 and bad[int(0.3 * n):].sum() <= 2
    x[100000:100500] = x[99999]                                    # nothing tells a short stuck stretch from it
    x[1000000:1000900] = 0.0                                       # but zeros in the noisy part are not data
    x[999999], x[1000900] = 1.0, 40.0
    assert D.not_recorded(x, 100.0)[1000000:1000900].all()


def test_zeros_at_the_ends_of_a_piece_far_from_zero_are_dropouts():
    rng = np.random.default_rng(4)
    x = np.round(rng.normal(7000, 40, 60000))
    x[:50] = 0.0
    x[-30:] = 0.0
    bad = D.not_recorded(x, 100.0)
    assert bad[:50].all() and bad[-30:].all() and bad.sum() == 80
    y = np.round(rng.normal(0, 40, 60000))
    y[0] = y[-1] = 0.0
    assert not D.not_recorded(y, 100.0).any()


def test_a_pool_that_loses_a_worker_ends_at_once():
    import signal
    import time
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    old = signal.signal(signal.SIGTERM, D._stop)                   # as the tool sets it before the pool starts
    try:
        pool = ProcessPoolExecutor(max_workers=2, initializer=D._worker_start)
        jobs = [pool.submit(time.sleep, 60) for _ in range(2)]
        time.sleep(1.0)
        began = time.time()
        os.kill(next(iter(pool._processes)), signal.SIGKILL)
        for job in jobs:
            with pytest.raises(BrokenProcessPool):
                job.result(timeout=30)
        pool.shutdown()
        assert time.time() - began < 30
    finally:
        signal.signal(signal.SIGTERM, old)


_cspec = importlib.util.spec_from_file_location(
    "check_wa_noise", os.path.join(os.path.dirname(__file__), "..", "scripts", "daily", "check_wa_noise.py"))
CHECK = importlib.util.module_from_spec(_cspec)
_cspec.loader.exec_module(CHECK)


def test_the_check_reads_a_good_day_and_reports_a_pick_file_it_cannot_read(tree, capsys):
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    assert _run(tree)[0] == 0
    CHECK.check_day(str(tree / "picks"), str(tree / "out"), 2020, 2)
    text = capsys.readouterr().out
    assert "[ok  ] files" in text and "[ok  ] rows" in text and "[ok  ] columns" in text
    assert "[FAIL] files" not in text and "[FAIL] measured" not in text and "[FAIL] collapse" not in text
    (tree / "picks" / "2020" / "002" / "picks_GR.FUR..HH.csv").write_bytes(b"\xff\xfe\x00 not a table \x00\n\x00")
    assert CHECK.check_day(str(tree / "picks"), str(tree / "out"), 2020, 2) == 1
    assert "not readable" in capsys.readouterr().out


def test_a_failed_line_of_the_check_fails_the_check_also_with_a_numpy_bool(tree, capsys):
    r = CHECK.Report()
    r.line(np.float64(0.5) < 0.01, "measured", "x")
    r.line(np.bool_(True), "rows", "y")
    assert r.failed == ["measured"] and CHECK.finish(r) == 1
    _write_day(str(tree / "sac"), DAY)
    _write_picks(str(tree / "picks"), [P1, P2])
    assert _run(tree)[0] == 0
    f = tree / "out" / "2020" / "002" / "wa_GR.FUR..HH.csv.gz"
    df = pd.read_csv(f, dtype={"id": str})
    amp = [c for c in df.columns if c.endswith("_pk")]
    df[amp] = np.nan
    df["note"] = "failed (made up)"
    df.to_csv(f, index=False)
    capsys.readouterr()
    assert CHECK.check_day(str(tree / "picks"), str(tree / "out"), 2020, 2) == 1
    out = capsys.readouterr().out
    assert "[FAIL] measured" in out and "CHECK FAILED" in out
