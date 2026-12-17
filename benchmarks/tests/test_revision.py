"""The revision's scoring rules on synthetic inputs: the bootstrap and its event keys, the channel
order of the SeisBench baselines, the streaming replay at equal noise span, at the update interval a
model can sustain and at the earliest report, and the static test's false positives on recorded noise.

    cd benchmarks && python -m pytest -q tests/test_revision.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import score_streaming as ss
import score_table2 as st2
import seisbench.models as sbm
import torch
from rpm_bench import stats, streaming_utils
from rpm_bench.native import channel_index, sliding_inference, window_offsets


def test_event_keys_by_dataset():
    assert stats.event_key("tw", "test_2019_123_0012345_SSLB_HH_0000042") == "2019_123_0012345"
    assert stats.event_key("instance", "singleEQ_11030611.IV.OFFI..HH_1200") == "11030611"
    assert stats.event_key("romplus", "singleEQ_2021_0001234_RO.BUC1..HH") == "2021_0001234"
    assert stats.event_key("rose", "2021_0001234_RO.BUC1..HH") == "2021_0001234"
    assert stats.event_key("ceed_nc", "singleEQ_nc73274465_NC.MDPB..HH.0808667") == "nc73274465"
    crew = "singleEQ_chunk3_bucket12$345,:3,:30000_s1200"
    assert stats.event_key("crew", crew, {"3/bucket12$345,:3,:30000": "ev9"}) == "ev9"
    assert stats.event_key("crew", crew) == "3/bucket12"  # the builder's own fallback key
    m = {"B084.PB_20111220205622_EV": "src1"}
    assert stats.event_key("stead", "B084.PB_20111220205622_EV", m) == "src1"
    assert stats.event_key("stead_h5", "singleEQ_B084.PB_20111220205622_EV", m) == "src1"
    assert stats.event_key("stead", "unmapped_EV", m) == "unmapped_EV"  # its own event


def test_bootstrap_resamples_whole_events_and_pairs_models():
    rng = np.random.default_rng(1)
    # 3 events: one with 8 records all correct, two with 1 record each wrong
    ok = np.array([[True] * 8 + [False, False], [True] * 8 + [True, False]])
    ev = ["a"] * 8 + ["b", "c"]
    tp, n, fp = stats.boot_counts(ok, ev, None, rng, 400)
    # every draw is made of whole events, so the record count is a sum of event sizes
    assert set(np.unique(n)) <= {1, 2, 3, 8, 9, 10, 16, 17, 18, 24}
    assert np.all(tp[1] >= tp[0])  # paired: model 1 is right wherever model 0 is
    f1 = stats.f1_from_counts(tp, n, fp)
    s = stats.summarize({"m0": f1[0], "m1": f1[1]}, ref="m0")
    assert s["m1"]["diff_vs_m0"]["p_le_0"] < 1.0 and s["m0"]["ci"][0] <= s["m0"]["ci"][1]
    nz = stats.boot_noise(np.array([[1, 0, 0, 0], [1, 1, 0, 0]], bool), rng, 200)
    assert nz.shape == (2, 200) and np.all(nz[1] >= nz[0])


def test_window_offsets_cover_the_record():
    assert window_offsets(9000, 9000, 1000) == [0]
    assert window_offsets(12000, 6000, 3000) == [0, 3000, 6000]
    assert window_offsets(13000, 6000, 3000) == [0, 3000, 6000, 7000]  # last window aligned to the end


class _CaptureModel:
    """Stands in for a SeisBench PhaseNet without weights: keeps the windows it is given."""

    in_samples = 100
    component_order = "ZNE"
    labels = "PSN"
    _annotate_args = {"overlap": (None, 50), "blinding": (None, (0, 0)), "stacking": (None, "avg")}
    default_args = {}

    def __init__(self):
        self.seen = []

    def annotate_batch_pre(self, x, argdict):
        return x

    def __call__(self, x):
        self.seen.append(x.numpy().copy())
        return torch.softmax(torch.zeros(x.shape[0], 3, x.shape[-1]), dim=1)

    def annotate_batch_post(self, batch, piggyback, argdict):
        return torch.transpose(batch, -1, -2)


def test_baselines_read_the_channels_in_the_order_of_their_weights():
    assert sbm.PhaseNet().component_order == sbm.EQTransformer().component_order == "ZNE"
    assert channel_index("ZNE") == [2, 1, 0] and channel_index("ENZ") == [0, 1, 2]
    with pytest.raises(ValueError):
        channel_index("ZNN")
    wf = np.tile(np.array([1.0, 2.0, 3.0], np.float32), (250, 1))  # (T, 3): E = 1, N = 2, Z = 3
    m = _CaptureModel()
    sliding_inference(m, wf, "phasenet", "cpu")
    assert np.all(m.seen[0][0, :, 0] == [3.0, 2.0, 1.0])  # Z, N, E as the weights expect
    m = _CaptureModel()
    sliding_inference(m, wf, "phasenet", "cpu", component_order="ENZ")  # the first submission
    assert np.all(m.seen[0][0, :, 0] == [1.0, 2.0, 3.0])


def _replay(ids, n_win, pick_at, delay=0.3, prob=0.9):
    rows = []
    for i in ids:
        for k in range(n_win):
            hit = k >= pick_at
            rows.append(dict(ID=i, network="TSMIP", station_id=i, evid="E1",
                             inference_endtime=pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=0.05 * k),
                             delay=delay + 0.05 * (k - pick_at) if hit else -1.0,
                             P_probability=prob if hit else -1.0,
                             Mask_probability=prob if hit else -1.0))  # fmt: skip
    return pd.DataFrame(rows)


def test_cadence_delays_and_equal_span():
    eq = ss.prepare(_replay(["s1", "s2"], 120, pick_at=20))
    nz = ss.prepare(_replay(["n1"], 1200, pick_at=1300))  # 60 s of noise, no pick
    every = ss.at_point(eq, nz, 2, 0.3, 0.3, 0.1)
    assert every["recall"] == 1.0 and every["delay"] == pytest.approx(0.3)
    c = ss.cadence(eq, nz, 2, (0.3, 0.3, 0.1), latency_ms=117.3)
    assert c["interval"] == pytest.approx(0.15) and c["phases"] == 3
    # phases 2, 0, 1 first report at windows 20, 21, 22 -> delays 0.30, 0.35, 0.40
    assert c["delay"] == pytest.approx(np.mean([0.30, 0.35, 0.40]))
    assert c["delay_with_latency"] == pytest.approx(c["delay"] + 0.1173)
    # a 60 s model replays noise from 60 s: equal span keeps the windows ending at >= 90 s
    kept = ss.equal_span(nz, window_sec=60.0)
    assert kept.k.min() == 0 and len(kept) == 600
    assert ss.noise_hours(kept) == pytest.approx(30.0 / 3600)
    assert len(ss.equal_span(nz, window_sec=90.0)) == 1200


def _station(i, delays, evid="E1", prob=0.9):
    """One replayed station record: window k reports the pick delay ``delays[k]`` (-1: no pick)."""
    t0 = pd.Timestamp("2020-01-01")
    return pd.DataFrame([dict(ID=i, network="TSMIP", station_id=i, evid=evid,
                              inference_endtime=t0 + pd.Timedelta(seconds=0.05 * k), delay=d,
                              P_probability=prob if d >= 0 else -1.0,
                              Mask_probability=prob if d >= 0 else -1.0)
                         for k, d in enumerate(delays)])  # fmt: skip


def test_streaming_scores_the_earliest_report():
    assert ss.PRE_P_SEC == streaming_utils.LOOP_PRE_P_SEC
    # first pick at window 20 (delay 0.30); at window 22 the pick moves later (delay 0.12)
    delays = [-1.0] * 20 + [0.30, 0.35, 0.12] + [0.12 + 0.05 * j for j in range(1, 98)]
    eq_raw, nz_raw = _station("s1", delays), _station("n1", [-1.0] * 1200, evid="E2")
    eq, nz = ss.prepare(eq_raw), ss.prepare(nz_raw)
    r = ss.at_point(eq, nz, 1, 0.3, 0.3, 0.1)
    assert r["recall"] == 1.0 and r["delay"] == pytest.approx(0.30)
    assert r["report_after_p"] == pytest.approx(20 * 0.05 - 1.0)  # window 20 ends at P + 0 s
    _, _, asap = ss.score(eq_raw, nz_raw)  # the first submission's rule: the smallest delay
    assert asap[3] == pytest.approx(0.12)
    c = ss.cadence(eq, nz, 1, (0.3, 0.3, 0.1), latency_ms=117.3)
    assert c["report_after_p_with_latency"] == pytest.approx(c["report_after_p"] + 0.1173)


def test_merged_noise_triggers():
    n = pd.DataFrame(dict(network="X", station_id=["n1"] * 4 + ["n2"], evid="E2",
                          inf_t=[10.30, 10.36, 10.41, 12.50, 10.30],
                          delay=[0.30, 0.35, 0.40, 0.50, 0.30]))  # fmt: skip
    # picks of n1 at 10.00, 10.01, 10.01 and 12.00 s: two triggers; n2 at 10.00 s: one
    assert ss.merged_triggers(n) == 3
    trig = n.assign(tt=(n.inf_t - n.delay).round(2))  # at_point's fp: the distinct pick times
    assert trig.groupby(["network", "station_id", "evid", "tt"]).ngroups == 4
    assert ss.merged_triggers(n.iloc[:0]) == 0


def test_streaming_false_trigger_counted_once_in_the_scores():
    """One noise trigger whose pick moves by 0.01 s: two false positives, or one with ``once``."""
    base = dict(P_probability=0.9, Mask_probability=0.9)
    eq = pd.DataFrame([dict(ID="a", k=1, delay=0.2, **base)])
    nz = pd.DataFrame([dict(network="N", station_id="S", evid="n", k=k, delay=0.2 + 0.05 * k,
                            inf_t=30.2 + 0.05 * k + 0.01 * k, **base) for k in (1, 2)])  # fmt: skip
    old, once = (ss.at_point(eq, nz, 1, 0.3, 0.3, 0.1, once=o) for o in (False, True))
    assert (old["fp"], old["fp_merged"]) == (2, 1) == (once["fp"], once["fp_merged"])
    assert old["precision"] == pytest.approx(1 / 3) and once["precision"] == pytest.approx(1 / 2)


def test_table2_false_positives_on_recorded_noise():
    hit = dict(mask_mean=0.9, inside_max_P=0.9, inside_max_S=0.9)
    trig = pd.DataFrame([
        dict(hdf5_index=0, trigger_idx=0, trigger_on_sec=5.0, trigger_off_sec=20.0, **hit),
        dict(hdf5_index=1, trigger_idx=0, trigger_on_sec=5.0, trigger_off_sec=20.0, **hit),
        dict(hdf5_index=1, trigger_idx=1, trigger_on_sec=40.0, trigger_off_sec=50.0,
             mask_mean=0.6, inside_max_P=0.9, inside_max_S=0.9),
        dict(hdf5_index=2, trigger_idx=0, trigger_on_sec=25.0, trigger_off_sec=35.0, **hit),
        dict(hdf5_index=3, trigger_idx=-1, trigger_on_sec=-999.0, trigger_off_sec=-999.0,
             mask_mean=0.0, inside_max_P=0.0, inside_max_S=0.0),
    ])  # fmt: skip
    # record 0 passes only in the padding; record 1 also passes after it; record 2 spans its end
    assert st2.real_noise_counts(trig, 30.0) == (2, 2)
    assert int(st2.joint_hit(st2.best(trig, "hdf5_index")).sum()) == 3
