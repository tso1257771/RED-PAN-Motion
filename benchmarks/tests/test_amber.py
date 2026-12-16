"""The AMBER loader on a synthetic copy of the released layout: which records it reads, their
channel order, names and labels, and the decimation to 1 kHz.

    cd benchmarks && python -m pytest -q tests/test_amber.py
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest
import run_native
import score_amber
from rpm_bench import datasets

NAN = np.nan
# event_id, station, split, category, npts, p, s, p2, s2
ROWS = [
    ("pnr-1_a", 0, "test", "earthquake", 3000, 1000, 1400, NAN, NAN),
    ("site_b", 1, "test", "earthquake", 2001, 600, 900, 1200, 1500),  # two events, both complete
    ("site_c", 0, "test", "earthquake", 3000, 600, 900, 1200, NAN),  # second event without an S
    ("site_d", 0, "test", "earthquake", 3000, 600, NAN, NAN, NAN),  # no S
    ("site_e", 0, "test", "earthquake", 3000, 900, 600, NAN, NAN),  # S before P
    ("site_f", 0, "train", "earthquake", 3000, 600, 900, NAN, NAN),
    ("site_noise_1", 3, "test", "noise", 3000, NAN, NAN, NAN, NAN),
]


@pytest.fixture
def amber_root(tmp_path):
    rec, wf = [], np.zeros((len(ROWS), 3, 3000), np.float32)
    rng = np.random.default_rng(0)
    for i, (ev, st, split, cat, npts, p, s, p2, s2) in enumerate(ROWS):
        wf[i, :, :npts] = rng.normal(size=(3, npts)) * np.array([[1.0], [10.0], [100.0]])  # N, E, Z
        r = dict(event_id=ev, station=st, split=split, trace_category=cat, dataset=ev.split("_")[0],
                 trace_name=f"bucket0${i},:3,:{npts}", trace_sampling_rate_hz=2000,
                 trace_component_order="NEZ", trace_p_arrival_sample=p, trace_s_arrival_sample=s,
                 trace_p2_arrival_sample=p2, trace_s2_arrival_sample=s2)  # fmt: skip
        r.update({f"trace_{ph}{k}_arrival_sample": NAN for ph in "ps" for k in "34"})
        rec.append(r)
    pd.DataFrame(rec).to_csv(tmp_path / "metadata.csv", index=False)
    with h5py.File(tmp_path / "waveforms.hdf5", "w") as h5:
        h5["data/bucket0"] = wf
    return tmp_path


def test_records(amber_root):
    assert list(datasets.amber_records(amber_root).evid) == ["pnr-1_a#0", "site_b#1", "site_noise_1#3"]


def test_iterators(amber_root):
    cfg = {"amber_root": amber_root}
    for ds, f in (("amber", 1.0), ("amber_1khz", 0.5)):
        eq, nz = (list(it) for it in run_native.iterators(ds, cfg, 0, 0, "raw"))
        assert [i["labelP_sec"] for _, i in eq] == [10.0 * f, 6.0 * f]
        assert [i["labelS_sec"] for _, i in eq] == [14.0 * f, 9.0 * f]
        assert [w.shape for w, _ in eq] == [(int(3000 * f), 3), (int(np.ceil(2001 * f)), 3)]
        assert nz[0][1]["label_type"] == "noise" and nz[0][1]["labelP_sec"] < 0
        std = eq[0][0].std(axis=0)  # E, N, Z
        assert std[1] < std[0] < std[2]


def test_decimation_moves_no_energy_before_an_arrival():
    x = np.zeros((1, 2000))
    x[0, 1000] = 1.0
    y = datasets.decimate_minimum_phase(x, 2)
    assert y.shape == (1, 1000)
    assert np.abs(y[0, :500]).max() < 1e-12 and np.abs(y[0, 500:504]).max() > 0.1
    level = datasets.decimate_minimum_phase(np.full((1, 400), 7.0), 2)
    assert np.allclose(level, 7.0)


def test_score():
    row = dict(label_type="earthquake", mask_peak=0.9, mask_mean=0.9, P_pick_prob=0.9,
               S_pick_prob=0.9, P_residual_sec=0.02, S_residual_sec=-0.04)  # fmt: skip
    df = pd.DataFrame([
        {**row, "evid": "a"},
        {**row, "evid": "b", "S_pick_prob": 0.1},
        {**row, "evid": "n", "label_type": "noise"},
    ])  # fmt: skip
    r = score_amber.score(df, pd.Series({"a": "pnr-1", "b": "x", "n": "x"}), 2000.0)
    assert (r["joint"]["tp"], r["joint"]["fp"], r["joint"]["n_eq"]) == (1, 1, 2)
    assert r["P"]["mae_ms"] == pytest.approx(1.0) and r["S"]["mae_ms"] == pytest.approx(2.0)
    assert (r["joint_without_pnr"]["tp"], r["joint_without_pnr"]["n_eq"]) == (0, 1)
