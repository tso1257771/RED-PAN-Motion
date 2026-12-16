"""The exclusion lists (rpm_bench.results.read_exclusions) and ``--exclude`` of the scorers: Table
II, Fig. 3, score_table5.py and the polarity-position scorers drop the listed records, on the synthetic
results tree of test_smoke.py."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest
from rpm_bench.results import exclusion_files, read_exclusions
from test_smoke import BENCH, ENV, STEAD_EQ, make_tree

EVID_COLS = ["evid", "label_type", "native_csv", "reason", "via_ceed_sc_mosaic_only"]
CEED_COLS = ["row", "trace_name", "reason", "via_ceed_sc_mosaic_only"]
SCRIPTS = [
    "score_table3.py",
    "score_fig3.py",
    "score_table5.py",
    "polarity_position/score.py",
    "polarity_position/score_at_pick.py",
]


def run(*args):
    r = subprocess.run(
        [sys.executable, *args], cwd=BENCH, env=ENV, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def write_list(path, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return make_tree(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="module")
def lists(tmp_path_factory):
    """An ``overlap/`` folder as the benchmark PC writes it: per-dataset exclusion lists (GeoNet
    empty, header only), the CEED polarity list with one record flagged via_ceed_sc_mosaic_only,
    and a shared-recordings list that a directory argument must not pick up."""
    d = tmp_path_factory.mktemp("overlap")
    write_list(d / "tw_test_exclude.csv", [("tw_1", "earthquake", "tw", "ev_Ponly_train", 0),
                                           ("tw_7", "earthquake", "tw", "ev_MOSAIC_val", 0)],
               EVID_COLS)  # fmt: skip
    write_list(d / "stead_test_exclude.csv",
               [(STEAD_EQ[5], "earthquake", "stead", "ev_MOSAIC_train", 0)], EVID_COLS)  # fmt: skip
    write_list(d / "geonet_test_exclude.csv", [], EVID_COLS)
    write_list(d / "ceed_polarity_test_exclude.csv",
               [(3, "nc3/XX.S3..HH", "ev_CEED_NC_MOSAIC_train", 0),
                (9, "nc9/XX.S9..HH", "ceedsc_mosaic_ev_train", 1)], CEED_COLS)  # fmt: skip
    write_list(d / "tw_test_shared_recordings.csv",
               [("tw_2", "earthquake", "tw", "rec_Ponly_train", 0)], EVID_COLS)  # fmt: skip
    return d


def test_read_exclusions(lists, tmp_path):
    files = exclusion_files([lists])
    assert [f.name for f in files] == sorted(f.name for f in lists.glob("*_test_exclude.csv"))
    drop = read_exclusions([lists])
    assert drop == {"tw": {"tw_1", "tw_7"}, "stead": {STEAD_EQ[5]},
                    "ceed_polarity": {"nc3/XX.S3..HH", "nc9/XX.S9..HH"}}  # fmt: skip
    assert "geonet" not in drop  # a header-only list excludes nothing
    # the flagged CEED record stays in with "keep"; the other lists carry no flag
    assert read_exclusions([lists], "keep")["ceed_polarity"] == {"nc3/XX.S3..HH"}
    # files add up, and a shared-recordings list is named explicitly
    both = read_exclusions([lists / "tw_test_exclude.csv", lists / "tw_test_shared_recordings.csv"])
    assert both == {"tw": {"tw_1", "tw_2", "tw_7"}}
    with pytest.raises(FileNotFoundError):
        read_exclusions([lists / "missing.csv"])
    with pytest.raises(FileNotFoundError):
        read_exclusions([tmp_path])  # no lists in it
    bad = tmp_path / "x_test_exclude.csv"
    pd.DataFrame({"name": ["a"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        read_exclusions([bad])
    with pytest.raises(ValueError):
        read_exclusions([lists], "maybe")


def _table3(cfg, out, *extra):
    run("score_table3.py", "--config", str(cfg), "--n-boot", "20", "--out-json", str(out), *extra)
    with open(out) as fh:
        return json.load(fh)


def test_score_table3_exclude(tree, lists, tmp_path):
    cfg, _ = tree
    base = _table3(cfg, tmp_path / "base.json")
    ex = _table3(cfg, tmp_path / "ex.json", "--exclude", str(lists), "--pick-f1",
                 "--pick-models", "edge", "phasenet_instance")  # fmt: skip
    assert "exclude" not in base
    assert [f.rsplit("/", 1)[-1] for f in ex["exclude"]["lists"]] == [
        f.name for f in exclusion_files([lists])
    ]
    removed = ex["exclude"]["removed"]
    assert removed["tw"] == {"eq": 2, "noise": 0} and removed["stead"] == {"eq": 1, "noise": 0}
    assert all(
        removed[ds] == {"eq": 0, "noise": 0} for ds in ("geonet", "crew", "instance", "rose")
    )
    for m in ("edge", "eqt_stead", "phasenet_instance"):  # every model loses the same records
        assert ex[m]["tw"]["n_eq"] == base[m]["tw"]["n_eq"] - 2
        assert ex[m]["stead"]["n_eq"] == base[m]["stead"]["n_eq"] - 1
        assert ex[m]["tw"]["n_noise"] == base[m]["tw"]["n_noise"]
        assert ex[m]["geonet"] == base[m]["geonet"]
    ev = ex["bootstrap"]["events"]  # the bootstrap resamples the remaining records
    assert ev["tw"]["records"] == base["bootstrap"]["events"]["tw"]["records"] - 2
    assert ex["edge"]["pick_f1"]["tw"]["P"]["n_eq"] == base["edge"]["tw"]["n_eq"] - 2
    assert ex["phasenet_instance"]["pick_f1"]["stead"]["S"]["n_eq"] == (
        base["edge"]["stead"]["n_eq"] - 1
    )


def _fig3(cfg, out, *extra):
    run("score_fig3.py", "--config", str(cfg), "--n-boot", "0", "--out", str(out), *extra)
    return pd.read_csv(out)


def test_score_fig3_exclude(tree, lists, tmp_path):
    cfg, _ = tree
    base = _fig3(cfg, tmp_path / "base.csv")
    ex = _fig3(cfg, tmp_path / "ex.csv", "--exclude", str(lists))
    for key in ("edge", "rpm", "eqt_instance"):
        b, e = (
            base[(base.key == key) & (base.bin != "noise")],
            ex[(ex.key == key) & (ex.bin != "noise")],
        )
        assert e.n_tw.sum() == b.n_tw.sum() - 2 and e.n_stead.sum() == b.n_stead.sum() - 1
        assert e.n_geonet.sum() == b.n_geonet.sum() and e.n.sum() == b.n.sum() - 3
    assert (ex[ex.bin == "noise"].n.values == base[base.bin == "noise"].n.values).all()


def test_rose_noise(tree, tmp_path):
    """``--rose-noise test``: Table II scores RoSE against the RoSE test noise windows and Fig. 3
    adds them to the pooled noise; a list drops a window named under "rose" (Table II) and
    "rose_noise_test" (Fig. 3)."""
    cfg, _ = tree
    base = _table3(cfg, tmp_path / "base.json")
    rn = _table3(cfg, tmp_path / "rn.json", "--rose-noise", "test")
    assert base["rose_noise"] == "none" and rn["rose_noise"] == "test"
    for m in ("edge", "eqt_stead", "phasenet_instance"):
        assert base[m]["rose"]["n_noise"] == 0 and rn[m]["rose"]["n_noise"] == 5
        assert rn[m]["rose"]["n_eq"] == base[m]["rose"]["n_eq"]
        assert all(rn[m][ds] == base[m][ds] for ds in ("stead", "geonet", "crew", "tw", "instance"))
    lst = tmp_path / "rose_known_issues.csv"
    write_list(lst, [("rose_noise_test_0", "noise", "rose", "flag:constant", 0),
                     ("rose_noise_test_0", "noise", "rose_noise_test", "flag:constant", 0),
                     ("rose_1", "earthquake", "rose", "late_s", 0)], EVID_COLS)  # fmt: skip
    ex = _table3(cfg, tmp_path / "ex.json", "--rose-noise", "test", "--exclude", str(lst))
    assert ex["exclude"]["removed"]["rose"] == {"eq": 1, "noise": 1}
    assert ex["edge"]["rose"]["n_noise"] == 4
    noise = lambda t: t[t.bin == "noise"].set_index("key").n  # noqa: E731
    f_base = noise(_fig3(cfg, tmp_path / "f_base.csv"))
    f_rn = noise(_fig3(cfg, tmp_path / "f_rn.csv", "--rose-noise", "test"))
    f_ex = noise(_fig3(cfg, tmp_path / "f_ex.csv", "--rose-noise", "test", "--exclude", str(lst)))
    assert ((f_rn - f_base) == 5).all() and ((f_rn - f_ex) == 1).all()


def _table5(cfg, out, *extra):
    run("score_table5.py", "--config", str(cfg), "--out-json", str(out), *extra)
    with open(out) as fh:
        return json.load(fh)


def test_score_table5_exclude(tree, lists, tmp_path):
    cfg, _ = tree
    base = _table5(cfg, tmp_path / "base.json")
    assert base["n_evaluated"] == 40 and "exclude" not in base
    ex = _table5(cfg, tmp_path / "ex.json", "--exclude", str(lists))
    assert ex["n_evaluated"] == 38 and ex["exclude"]["removed"] == 2
    assert ex["exclude"]["listed"] == 2 and ex["exclude"]["via_ceed_sc_mosaic"] == "drop"
    keep = _table5(cfg, tmp_path / "keep.json", "--exclude",
                   str(lists / "ceed_polarity_test_exclude.csv"), "--via-ceed-sc-mosaic", "keep")  # fmt: skip
    assert keep["n_evaluated"] == 39 and keep["exclude"]["removed"] == 1
    assert sum(ex["label_counts"].values()) == 38


def test_polarity_position_keep_rows(lists, tmp_path):
    sys.path.insert(0, str(BENCH / "polarity_position"))
    import score as polscore

    rec = pd.DataFrame(
        dict(
            row=range(12),
            trace_name=[f"nc{i}/XX.S{i}..HH" for i in range(12)],
            region=["nc"] * 6 + ["sc"] * 6,
            year=[2021, 2022, 2023] * 4,
            p_sample=3000,
            s_sample=4000,
            gt_polarity=["U", "D"] * 6,
            duplicate_of_earlier_row=[False] * 11 + [True],  # row 11 repeats an earlier record
        )
    )
    records = tmp_path / "records.csv"
    rec.to_csv(records, index=False)
    assert polscore.keep_rows(records, None) is None
    assert polscore.keep_rows(records, None, [lists]) == set(range(11)) - {3, 9}
    assert polscore.keep_rows(records, None, [lists], "keep") == set(range(11)) - {3}
    q = "region == 'sc'"
    assert polscore.keep_rows(records, q) == set(range(6, 11))
    assert polscore.keep_rows(records, q, [lists]) == set(range(6, 11)) - {9}


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_names_the_option(script):
    out = run(script, "--help")
    assert "--exclude" in out
    assert ("--via-ceed-sc-mosaic" in out) == (
        script != "score_table3.py" and script != "score_fig3.py"
    )
