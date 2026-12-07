"""Wood-Anderson amplitudes with their noise (redpan_motion/wa_noise.py)."""
import numpy as np
import obspy
import pytest
from obspy import UTCDateTime

from redpan_motion import wa_noise as W

FS = 100.0
N = 40000
P, S = 20000, 20400
T0 = UTCDateTime(2020, 1, 1)


@pytest.fixture(scope="module")
def inv():
    return obspy.read_inventory()                              # GR.FUR HH*: full responses


def _noise(seed=0, n=N):
    return np.random.default_rng(seed).normal(0, 200, (3, n))


def _burst(n, onset, freq, amp, decay_sec=3.0):
    t = np.arange(n) / FS
    x = np.zeros(n)
    m = t >= onset / FS
    x[m] = amp * np.exp(-(t[m] - onset / FS) / decay_sec) * np.sin(2 * np.pi * freq * (t[m] - onset / FS))
    return x


def _quake(amp=2e5, p=P, s=S, n=N):
    return np.vstack([_burst(n, p, 8.0, 0.3 * amp, 1.0) + _burst(n, s, 3.0, amp) for _ in range(3)])


def _measure(raw, inv, **kw):
    return W.measure_pair(raw, P, S, inv, "GR", "FUR", "", "HH", T0, **kw)


def test_the_column_list_is_keys_pair_numbers_and_eight_numbers_per_band_and_component():
    assert len(W.AMP_COLUMNS) == 7 * 3 * 8
    assert len(W.COLUMNS) == len(set(W.COLUMNS)) == 4 + 14 + 23 + 168
    assert set(W.empty_row()) == set(W.PAIR_COLUMNS + W.AMP_COLUMNS)


def test_every_number_of_a_clear_quake_is_filled(inv):
    row = _measure(_noise() + _quake(), inv)
    assert all(np.isfinite(row[c]) and row[c] > 0 for c in W.AMP_COLUMNS)
    assert row["kind"] == "VEL" and row["version"] == W.WA_NOISE_VERSION and "obspy" in row["version"]
    assert row["sens_E"] > 1e8
    assert (row["chan_E"], row["chan_N"], row["chan_Z"]) == ("HHE", "HHN", "HHZ")
    assert row["az_E"] == 90.0 and row["az_N"] == 0.0
    assert row["sp_s"] == 4.0 and row["noise_blocks_E"] == 12 and row["gap_sig_E"] == 0.0 and row["gap_noise_Z"] == 0.0
    assert row["win_end_s"] == pytest.approx(4.0 + 1.9 * 4.0, abs=0.02)
    assert row["noise_win_s"] == pytest.approx(row["win_end_s"] + 1.0, abs=0.02)
    assert row["WA10_E_pk"] > 20 * row["WA10_E_npk"]
    assert 4.0 <= row["tpk_WA10"] <= 6.0                       # the peak is in the S wave


def test_a_signal_above_all_corners_is_the_same_in_every_band(inv):
    row = _measure(_noise() * 0.01 + _quake(), inv)
    bands = [row[f"{b}_E_pk"] for b in W.BAND_NAMES[:4]]         # the S wave is 3 Hz: bands up to 1 Hz pass it
    assert max(bands) / min(bands) < 1.05


def test_the_quake_does_not_reach_the_noise_numbers(inv):
    noise = _noise()
    quiet = _measure(noise, inv)
    loud = _measure(noise + _quake(amp=3e6), inv)              # more than 10,000 times the noise
    assert loud["WA10_E_pk"] > 1e4 * quiet["WA10_E_npk"]
    for band in W.BAND_NAMES:
        assert loud[f"{band}_E_npk"] == pytest.approx(quiet[f"{band}_E_npk"], rel=0.10)
        for m in ("nbpk", "nbrms"):
            assert loud[f"{band}_E_{m}"] == pytest.approx(quiet[f"{band}_E_{m}"], rel=0.02)


def test_a_spike_in_one_block_changes_the_noise_peak_but_not_the_block_medians(inv):
    noise = _noise()
    spiked = noise.copy()
    spiked[:, P - 1200:P - 1150] += 50000.0 * np.sin(2 * np.pi * 5.0 * np.arange(50) / FS)
    a, b = _measure(noise, inv), _measure(spiked, inv)
    assert b["WA10_E_npk"] > 5 * a["WA10_E_npk"]
    assert b["WA10_E_nbpk"] == pytest.approx(a["WA10_E_nbpk"], rel=0.15)
    assert b["WA10_E_nbrms"] == pytest.approx(a["WA10_E_nbrms"], rel=0.15)


def test_the_cut_window_ends_three_seconds_before_the_next_pick(inv):
    later = P + 900
    raw = _noise() + _quake() + _quake(amp=3e6, p=later, s=later + 100)
    row = _measure(raw, inv, next_p_idx=later)
    assert row["cut_end_s"] == 6.0 and row["next_p_s"] == 9.0
    assert row["WA10_E_pk"] > 5 * row["WA10_E_pkc"]            # the larger later quake is only in the full window
    alone = _measure(_noise() + _quake(), inv)
    assert row["WA10_E_pkc"] == pytest.approx(alone["WA10_E_pk"], rel=0.05)


def test_the_cut_window_never_ends_before_the_s_wave_has_passed():
    w = W.windows(P, S, N, next_p_idx=P + 100)
    assert w["cut_end"] == S + 200                             # S + max(2 s, 0.3 (S - P))
    assert w["s_hi"] == w["cut_end"]


def test_without_a_next_pick_both_windows_are_the_same(inv):
    row = _measure(_noise() + _quake(), inv)
    assert row["cut_end_s"] == row["win_end_s"]
    assert row["WA0_N_pkc"] == row["WA0_N_pk"]


def test_samples_that_were_not_recorded_are_left_out_of_the_noise_of_that_component(inv):
    valid = np.ones((3, N), bool)
    valid[0, P - 2000:P - 1500] = False
    row = _measure(_noise() + _quake(), inv, valid=valid)
    assert row["noise_blocks_E"] == 11 and row["gap_noise_E"] > 0.2 and row["gap_sig_E"] == 0.0
    assert row["noise_blocks_N"] == 12 and row["gap_noise_N"] == 0.0
    assert np.isfinite(row["WA10_E_nbpk"])


def test_a_dead_vertical_does_not_remove_the_horizontals(inv):
    valid = np.ones((3, N), bool)
    valid[2] = False
    row = _measure(_noise() + _quake(), inv, valid=valid)
    assert row["WA10_E_pk"] > 0 and row["WA10_N_pk"] > 0 and np.isnan(row["WA10_Z_pk"])
    assert row["gap_sig_Z"] == 1.0 and row["chan_Z"] == "" and np.isnan(row["raw_max_Z"])


def test_a_window_without_recorded_data_gets_no_amplitude(inv):
    valid = np.ones((3, N), bool)
    valid[:, P - 200:] = False
    row = _measure(_noise() + _quake(), inv, valid=valid)
    assert all(np.isnan(row[c]) for c in W.AMP_COLUMNS) and row["gap_sig_E"] == 1.0


def test_a_pair_at_the_start_of_the_record_has_no_noise_numbers(inv):
    raw = _noise() + _quake(p=300, s=700)
    row = W.measure_pair(raw, 300, 700, inv, "GR", "FUR", "", "HH", T0)
    assert row["noise_blocks_E"] == 0 and np.isnan(row["WA10_E_npk"]) and np.isnan(row["WA10_E_nbpk"])
    assert row["WA10_E_pk"] > 0


def test_the_previous_pick_is_kept_as_seconds(inv):
    row = _measure(_noise() + _quake(), inv, prev_p_idx=P - 1234)
    assert row["prev_p_s"] == 12.34


def test_without_a_response_the_amplitudes_stay_empty():
    row = W.measure_pair(_noise() + _quake(), P, S, None, "GR", "FUR", "", "HH", T0)
    assert row["sp_s"] == 4.0 and all(np.isnan(row[c]) for c in W.AMP_COLUMNS)
    other = W.measure_pair(_noise(), P, S, obspy.read_inventory(), "XX", "NONE", "", "HH", T0)
    assert all(np.isnan(other[c]) for c in W.AMP_COLUMNS) and other["raw_max_E"] > 0 and other["chan_E"] == ""


def test_the_raw_range_is_in_counts_with_the_offset_kept(inv):
    row = _measure(_noise() * 0 + _quake(amp=8e6) + 1000.0, inv)
    assert 5e6 < row["raw_max_E"] < 8.1e6 and -8.1e6 < row["raw_min_E"] < -5e6
    assert row["raw_max_E"] + row["raw_min_E"] > 0             # the offset of 1000 counts is not taken off


def test_spans_mask_marks_the_samples_inside_the_spans():
    m = W.spans_mask([(T0 + 1, T0 + 5), (T0 + 7, T0 + 10)], T0, 1100)
    assert not m[:100].any() and m[100:501].all() and not m[501:700].any() and m[700:1001].all()
    assert not m[1001:].any()


def test_the_swing_of_a_sine_is_its_amplitude_and_its_period():
    t = np.arange(1000) / FS
    half, period = W.swing(3.0 * np.sin(2 * np.pi * 2.0 * t))
    assert half == pytest.approx(3.0, rel=0.01) and period == pytest.approx(0.5, abs=0.02)
    assert np.isnan(W.swing(np.arange(10.0))[0])


def test_the_swing_counts_a_flat_top_as_one_point():
    half, period = W.swing(np.array([0.0, 1.0, 5.0, 5.0, 1.0, -4.0, -1.0, 0.0]))
    assert half == 4.5 and period == pytest.approx(2 * 3 / FS)
    clipped = np.clip(3.0 * np.sin(2 * np.pi * 2.0 * np.arange(1000) / FS), -2.0, 2.0)
    assert W.swing(clipped)[0] == pytest.approx(2.0)


def test_the_swing_and_the_peak_of_a_quake_agree_and_the_period_is_that_of_the_s_wave(inv):
    row = _measure(_noise() * 0.01 + _quake(), inv)
    assert row["WA10_E_p2t"] == pytest.approx(row["WA10_E_pk"], rel=0.15)
    assert row["WA10_E_per"] == pytest.approx(1 / 3.0, abs=0.05)


def test_the_california_band_is_measured_too(inv):
    row = _measure(_noise() + _quake(), inv)
    assert row["WA05L10_E_pk"] == pytest.approx(row["WA05_E_pk"], rel=0.1)


def test_a_station_registered_as_1_2_3_has_all_three_components():
    """The vertical of a borehole station is HN3 in its station file; the lookup must not depend on another table."""
    import copy
    inv = copy.deepcopy(obspy.read_inventory()).select(station="FUR", channel="HH?")
    for cha in inv[0][0]:
        cha.code = "HH" + {"E": "2", "N": "1", "Z": "3"}[cha.code[-1]]
    raw = np.random.default_rng(0).normal(0, 100, (3, 60000))
    t0 = inv[0][0][0].start_date + 86400 * 30
    phys, used = W.corrected_traces(raw, 0, 60000, inv, "GR", "FUR", "", "HH", t0, "DISP")
    assert used == {"E": "HH2", "N": "HH1", "Z": "HH3"}


def test_the_response_is_the_one_valid_at_the_p_time(inv):
    """The cut starts 90 s or more before P. An instrument changed between the start of the cut and P must not
    give the quake the response of the old instrument."""
    import copy
    change = T0 + P / FS - 20.0                                 # 20 s before P, inside the cut
    new = copy.deepcopy(inv).select(station="FUR", channel="HH?")
    two = copy.deepcopy(new)
    for cha in list(two[0][0]):
        old = copy.deepcopy(cha)
        old.end_date = change
        old.response.response_stages[0].stage_gain *= 10.0
        old.response.instrument_sensitivity.value *= 10.0
        cha.start_date = change
        two[0][0].channels.append(old)
    raw = _noise() + _quake()
    row = W.measure_pair(raw, P, S, two, "GR", "FUR", "", "HH", T0)
    want = W.measure_pair(raw, P, S, new, "GR", "FUR", "", "HH", T0)
    assert row["WA10_E_pk"] == pytest.approx(want["WA10_E_pk"], rel=1e-6)
    assert row["sens_E"] == pytest.approx(want["sens_E"])
