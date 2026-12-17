"""Table III (polarity_position/run_moved.py, score_moved.py): the model's own pick and the scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "polarity_position"))

import common
import run_moved
import run_short
import score_moved


def _trace(**peaks):
    p = np.zeros(400)
    for at, height in peaks.items():
        p[int(at[1:])] = height
    return p


def test_own_pick_is_the_highest_peak_near_the_catalog_p():
    p = _trace(s100=0.4, s190=0.6, s260=0.99)  # the catalog P is at 150; 260 is too far from it
    assert run_moved.own_pick(p, 150, distance=50) == 190
    assert run_moved.own_pick(p, 140, distance=50) == 190  # exactly 0.5 s away
    assert run_moved.own_pick(p, 30, distance=50) is None


def test_steps_are_the_positions_of_the_table():
    assert run_moved.STEPS == (-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50)


def test_fill_of_a_position_does_not_depend_on_the_list_of_positions():
    """The centre has the seed of the saved test of run_short.py, whatever positions are asked."""
    for model, centre in (("ross", 200), ("ditingmotion", 64)):
        default = dict(run_short.seeded_targets(model))
        assert tuple(default) == common.SHORT_POSITIONS[model] and list(default.values()) == [
            0,
            1,
            2,
        ]
        assert dict(run_short.seeded_targets(model, [centre - 10, centre]))[centre] == 1


def test_a_record_needs_a_pick_and_a_polarity():
    up = np.array([0.9, 0.1, 0.9, 0.2, 0.9, np.nan])
    down = np.array([0.1, 0.8, 0.1, 0.1, 0.1, np.nan])
    label = np.array(["U", "D", "D", "U", "U", "U"])
    picked = np.array([True, True, True, True, False, False])
    # two correct, one wrong, one below the polarity threshold, two without a pick
    c = score_moved.counts(up, down, label, picked, 0.3)
    assert c == (2, 3, 6)
    precision, recall, f1 = score_moved.precision_recall_f1(*c)
    assert (precision, recall) == pytest.approx((2 / 3, 1 / 3))
    assert f1 == pytest.approx(2 * precision * recall / (precision + recall))


def test_table_takes_the_picks_of_a_picker_for_a_classifier():
    n, k = 4, len(run_moved.STEPS)
    base = dict(position_s=np.asarray(run_moved.STEPS) / 100, source_row=np.arange(n),
                label=np.array(["U"] * n), up=np.full((n, k), 0.9), down=np.zeros((n, k)))  # fmt: skip
    p_score = np.full((n, k), 0.9)
    p_score[0] = 0.2  # one record without a P pick
    runs = [dict(base, model="edge_rp90", p_score=p_score), dict(base, model="ross")]
    at_pick = dict(ross=dict(source_row=np.arange(n), label=base["label"], up=np.full(n, 0.9),
                             down=np.zeros(n), picked=p_score[:, 5] >= 0.3))  # fmt: skip
    t = score_moved.table(runs, at_pick, 0.3, 0.3)
    recall = t.filter(like="recall_").to_numpy()
    assert recall.shape == (2, 11) and (recall[0] == 0.75).all() and (recall[1] == 1.0).all()
    assert t.recall.tolist() == [0.75, 0.75] and t.precision.tolist() == [1.0, 1.0]
