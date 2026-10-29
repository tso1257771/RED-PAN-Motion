"""Tests for the spectrum-matched noise that pads a record at its ends.

Both pads were matched to the start of the record. Where a record ends in
coda, the back pad then joined loud coda to quiet noise, and the model could
take that step for an onset. The noise also came from the global np.random
state, so the output of sliding mode changed from run to run. The RoSE toolkit
found and fixed the same code, which it had copied from RED-PAN.
"""
import numpy as np
from obspy import Stream, Trace

from redpan_motion.inference import REDPANPredictor
from redpan_motion.models import build_edge_rp90
from redpan_motion.utils.waveform import (
    generate_matching_noise,
    pad_waveform_with_noise,
    sac_len_complement,
)

PAD = 3000


def _quiet_then_loud(n=12000, quiet=1.0, loud=100.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, quiet, n)
    x[n // 2:] = rng.normal(0.0, loud, n - n // 2)
    return x


def test_each_pad_matches_its_own_end_of_the_record():
    x = _quiet_then_loud()
    front = pad_waveform_with_noise(x, PAD, pad_position='front')[:PAD]
    back = pad_waveform_with_noise(x, PAD, pad_position='back')[-PAD:]
    assert 0.5 < np.std(front) < 2.0
    assert 50.0 < np.std(back) < 200.0


def test_length_complement_pads_from_the_end_of_the_trace():
    st = Stream([Trace(_quiet_then_loud(n=8000)), Trace(np.zeros(12000))])
    sac_len_complement(st, max_length=12000, pad_mode='noise')
    assert len(st[0].data) == 12000
    assert np.std(st[0].data[8000:]) > 50.0


def test_a_generator_makes_the_noise_repeatable():
    ref = np.random.default_rng(1).normal(size=2000)
    a = generate_matching_noise(ref, 500, rng=np.random.default_rng(7))
    b = generate_matching_noise(ref, 500, rng=np.random.default_rng(7))
    assert np.array_equal(a, b)


def _record():
    return np.random.default_rng(2).normal(size=(3, 15000)).astype(np.float32)


def test_sliding_output_is_repeatable_by_default():
    pred = REDPANPredictor(model=build_edge_rp90(), pred_npts=9000, device="cpu")
    first = pred.predict_array(_record(), mode="sliding")
    np.random.seed(123)  # the global state no longer reaches the pads
    second = pred.predict_array(_record(), mode="sliding")
    for a, b in zip(first, second):
        assert np.array_equal(a, b)


def test_no_seed_follows_the_global_state():
    pred = REDPANPredictor(model=build_edge_rp90(), pred_npts=9000, device="cpu",
                           noise_seed=None)
    np.random.seed(5)
    first = pred.predict_array(_record(), mode="sliding")
    np.random.seed(5)
    second = pred.predict_array(_record(), mode="sliding")
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
