"""The RoSE loader on a synthetic copy of the released SeisBench layout: which traces it reads,
their channel order, names, labels and events.

    cd benchmarks && python -m pytest -q tests/test_rose.py
"""

from __future__ import annotations

import logging

import h5py
import numpy as np
import pandas as pd
import pytest
import run_native
from rpm_bench import datasets, results, stats
from rpm_bench.constants import DT

COLS = [
    "trace_name",
    "trace_name_original",
    "trace_npts",
    "split",
    "trace_p_arrival_sample",
    "trace_s_arrival_sample",
]
ROWS = {
    "2014": [
        ("bucket0$0,:3,:1000", "2014_0000001_RO.AAA..HH", 1000, "test", 300, 500),
        ("bucket0$1,:3,:900", "2014_0000001_RO.BBB..HH", 900, "test", 310, np.nan),  # P only
        ("bucket0$2,:3,:1000", "2014_0000002_RO.CCC..HH", 1000, "train", 300, 520),
        ("2014_0000003_RO.DDD..HH", np.nan, 800, "test", 200, 450),  # stored under its own name
    ],
    "2015": [
        ("bucket0$0,:3,:1000", "2015_0000004_RO.EEE..HH", 1000, "test", 250, 600),
        ("bucket0$1,:3,:1000", "2015_0000005_RO.FFF..HH", 1000, "test", 250, 600),  # ends in inf
    ],
}
NONFINITE = "2015_0000005_RO.FFF..HH"  # in the metadata, skipped by the trace iterator
EXPECTED = {
    "2014_0000001_RO.AAA..HH": (300, 500, 1000),
    "2014_0000003_RO.DDD..HH": (200, 450, 800),
    "2015_0000004_RO.EEE..HH": (250, 600, 1000),
}


def zne(npts: int) -> np.ndarray:
    """(3, npts) Z, N, E samples whose amplitudes are 3, 2 and 1."""
    x = np.sin(2 * np.pi * 5.0 * DT * np.arange(npts)).astype(np.float32)
    return np.stack([3 * x, 2 * x, x])


@pytest.fixture
def rose_root(tmp_path):
    """Two earthquake chunks in the released layout; the noise chunk has no files, so reading it
    would fail."""
    root = tmp_path / "rose"
    root.mkdir()
    (root / "chunks").write_text("2014\n2015\nnoise2014\n")
    for chunk, rows in ROWS.items():
        md = pd.DataFrame(rows, columns=COLS).assign(
            trace_sampling_rate_hz=100.0,
            trace_component_order="ZNE",
            trace_category="earthquake_local",
            trace_p_status="manual",
            trace_s_status=[
                "repick" if ("DDD" in str(n) or "FFF" in str(n)) else "manual" for n in rows
            ],
        )
        md.to_csv(root / f"metadata{chunk}.csv", index=False)
        with h5py.File(root / f"waveforms{chunk}.hdf5", "w") as h:
            bucket = np.zeros((3, 3, 1000), np.float32)
            for row in rows:
                name, npts = row[0], row[2]
                if "$" in name:
                    bucket[int(name.split("$")[1].split(",")[0]), :, :npts] = zne(npts)
                else:
                    h.create_dataset(f"data/{name}", data=zne(npts))
            if chunk == "2015":
                bucket[1, 2, 999] = np.inf  # FFF: the last E sample, as in 122 released BH traces
            h.create_dataset("data/bucket0", data=bucket)
    return root


def test_rose_records_select_the_split_with_both_labels(rose_root):
    df = datasets.rose_records(rose_root)
    assert sorted(df.evid) == sorted([*EXPECTED, NONFINITE])
    assert set(datasets.rose_records(rose_root, "train").evid) == {"2014_0000002_RO.CCC..HH"}
    assert results.rose_manual_evids({"rose_root": rose_root}) == {
        "2014_0000001_RO.AAA..HH",
        "2015_0000004_RO.EEE..HH",
    }
    only = {"2015_0000004_RO.EEE..HH"}
    out = list(datasets.iter_rose_eq(rose_root, filt="raw", evids=only))
    assert [info["evid"] for _, info in out] == sorted(only)


def test_iter_rose_eq_reads_whole_traces_in_enz_order(rose_root, caplog):
    with caplog.at_level(logging.WARNING, logger="rpm_bench.datasets"):
        out = list(datasets.iter_rose_eq(rose_root, filt="raw"))
    assert [info["evid"] for _, info in out] == list(EXPECTED)  # NONFINITE is skipped
    assert "skipped 1 of 4 traces" in caplog.text
    for wf, info in out:
        p, s, npts = EXPECTED[info["evid"]]
        assert wf.shape == (npts, 3)
        assert info["label_type"] == "earthquake"
        assert info["labelP_sec"] == pytest.approx(p * DT)
        assert info["labelS_sec"] == pytest.approx(s * DT)
        std = wf.std(axis=0)  # E, N, Z: amplitudes 1, 2, 3
        assert std[1] / std[0] == pytest.approx(2.0, rel=1e-3)
        assert std[2] / std[0] == pytest.approx(3.0, rel=1e-3)
    assert len(list(datasets.iter_rose_eq(rose_root, max_eq=2, filt="raw"))) == 2


def test_rose_events_and_runner(rose_root):
    assert [stats.event_key("rose", e) for e in EXPECTED] == [
        "2014_0000001",
        "2014_0000003",
        "2015_0000004",
    ]
    eq, nz = run_native.iterators("rose", {"rose_root": rose_root}, 0, 0, "raw")
    assert [info["evid"] for _, info in eq] == list(EXPECTED)
    assert list(nz) == []
