"""The sliding scheme of each release (rpm_bench.native): the SeisBench loop against
``model.annotate`` with the released arguments of the weights, the RED-PAN loop against its
definition, and the window grid against SeisBench's ``_cut_fragments_array``."""

import numpy as np
import obspy
import pytest
import seisbench.models as sbm
import torch

from rpm_bench import native
from rpm_bench.static import per_channel_norm

T0 = obspy.UTCDateTime(2000, 1, 1)


def test_window_offsets_cover_the_record():
    assert native.window_offsets(9000, 9000, 1000) == [0]
    assert native.window_offsets(6000, 9000, 1000) == [0]  # a shorter record: one window
    assert native.window_offsets(9000, 3001, 1501) == [0, 1501, 3002, 4503, 5999]  # PhaseNet, 90 s
    assert native.window_offsets(9000, 6000, 3000) == [0, 3000]  # EQTransformer, 90 s
    assert native.window_offsets(12000, 9000, 1000) == [0, 1000, 2000, 3000]  # a 90 s model, 120 s
    assert native.window_offsets(12500, 9000, 1000) == [0, 1000, 2000, 3000, 3500]


def test_window_offsets_match_seisbench_cut_fragments():
    for T, L, overlap in [(9000, 3001, 1500), (9000, 6000, 3000), (17800, 3001, 1500),
                          (17800, 6000, 3000), (4567, 3001, 1500), (12345, 6000, 3000)]:  # fmt: skip
        sb = np.arange(0, T - L + 1, L - overlap)  # WaveformModel._cut_fragments_array
        if sb[-1] + L < T:
            sb = np.concatenate([sb, [T - L]])
        assert native.window_offsets(T, L, L - overlap) == sb.tolist()


def test_released_args_are_the_class_defaults_superseded_by_the_weights():
    m = sbm.PhaseNet()  # no weights: the class defaults
    args = native.released_annotate_args(m)
    assert args["overlap"] == m._annotate_args["overlap"][1] and args["stacking"] == "avg"
    m.default_args["blinding"] = (250, 250)  # as the metadata of the released weights does
    assert native.released_annotate_args(m)["blinding"] == (250, 250)


def _record(T, seed=0):
    rng = np.random.default_rng(seed)
    wf = rng.standard_normal((T, 3)).astype(np.float32)
    wf[T // 3 : T // 3 + 300] *= 8.0  # a burst, so the outputs are not flat
    return wf


def _stream(wf_TC):
    st = obspy.Stream()
    for k, ch in enumerate("ENZ"):
        tr = obspy.Trace(wf_TC[:, k].astype(np.float32))
        tr.stats.update(dict(network="XX", station="TEST", channel="HH" + ch,
                             sampling_rate=100.0, starttime=T0))  # fmt: skip
        st += tr
    return st


def _annotate_arrays(model, wf_TC):
    """``model.annotate`` with the released arguments, as arrays over the record (NaN where it
    predicts nothing), keyed by label."""
    out = {}
    for tr in model.annotate(_stream(wf_TC)):
        start = int(round((tr.stats.starttime - T0) * 100))
        arr = np.full(wf_TC.shape[0], np.nan, np.float32)
        arr[start : start + len(tr.data)] = tr.data
        out[tr.stats.channel.split("_")[-1]] = arr
    return out


@pytest.mark.parametrize(
    "spec,kind,third,T",
    [
        ("phasenet:instance", "phasenet", "N", 9000),
        ("phasenet:stead", "phasenet", "N", 12345),
        ("eqt:stead", "eqt", "Detection", 9000),
        ("eqt:instance", "eqt", "Detection", 17800),
    ],
)
def test_sliding_inference_matches_annotate(spec, kind, third, T):
    try:
        model, _ = native.load_model(spec, "cpu")
    except Exception as e:  # the weights are neither cached nor downloadable
        pytest.skip(f"{spec} weights unavailable: {e}")
    args = native.released_annotate_args(model)
    assert args["blinding"][0] > 0  # the released weights blind the window ends
    wf = _record(T)
    ref = _annotate_arrays(model, wf)
    # On some record lengths annotate reads one sample fewer than the stream holds (the end-time
    # rounding of stream_to_array); its output tells how many it read, and on those samples the
    # loop must agree exactly ...
    n = int(np.flatnonzero(np.isfinite(ref["P"]))[-1]) + 1 + args["blinding"][1]
    assert n in (T - 1, T)
    b0, b1 = args["blinding"]
    L = model.in_samples
    exact = native.sliding_inference(model, wf[:n], kind, "cpu")
    # the first and the last window through the model, unblinded: what the record ends keep
    order = native.channel_index(model.component_order)
    own = []
    for off in (0, n - L):
        x = model.annotate_batch_pre(torch.from_numpy(wf[off : off + L, order].T[None].copy()), args)
        with torch.no_grad():
            raw = model.annotate_batch_post(model(x), None, {**args, "blinding": (0, 0)})
        own.append(raw.float().numpy()[0])
    for ours, label in zip(exact, ["P", "S", third]):
        theirs = ref[label][:n]
        m = np.isfinite(theirs)
        assert (~m).sum() == b0 + b1 and m[b0 : n - b1].all()  # annotate drops the record ends only
        assert np.abs(ours[m] - theirs[m]).max() < 1e-5
        col = list(model.labels).index(label)
        assert np.abs(ours[:b0] - own[0][:b0, col]).max() < 1e-5  # the first window's own prediction
        assert np.abs(ours[n - b1 :] - own[1][L - b1 :, col]).max() < 1e-5  # the last window's
    # ... and on the whole record only the last window, at most one sample later, can differ
    full = native.sliding_inference(model, wf, kind, "cpu")
    for ours, label in zip(full, ["P", "S", third]):
        m = np.isfinite(ref[label])
        assert np.abs(ours[m] - ref[label][m]).max() < 1e-3


class _Net(torch.nn.Module):
    """Stands in for a RED-PAN network: P = the normalized E input, S = z_raw, detector = 1."""

    def forward(self, x, z_raw=None):
        B, _, L = x.shape
        pk = torch.zeros(B, 3, L)
        pk[:, 0] = x[:, 0]
        if z_raw is not None:
            pk[:, 1] = z_raw[:, 0]
        return pk, torch.ones(B, 2, L)


class _Handle:
    is_redpan60 = False

    def __init__(self, L):
        self.in_samples = L
        self.backbone = type("B", (), {"inner": _Net()})()


def test_redpan_sliding_adds_windows_with_the_gaussian_weights():
    L, T = 3000, 7500
    wf = _record(T, seed=1)
    p, s, d = native.sliding_inference_redpan(_Handle(L), wf, "cpu")
    offsets = native.window_offsets(T, L, 1000)
    assert offsets == [0, 1000, 2000, 3000, 4000, 4500]
    w = native.gaussian_weights(L)
    assert w.shape == (L,) and np.argmax(w) == L // 2 and w[0] < 0.02 * w[L // 2]
    exp_p = np.zeros(T)
    exp_s = np.zeros(T)
    wsum = np.zeros(T)
    for off in offsets:
        win = wf[off : off + L].T
        exp_p[off : off + L] += per_channel_norm(win)[0] * w
        exp_s[off : off + L] += win[2] / np.abs(win[2]).max() * w
        wsum[off : off + L] += w
    assert np.abs(p - exp_p / wsum).max() < 1e-5
    assert np.abs(s - exp_s / wsum).max() < 1e-5
    assert np.abs(d - 1.0).max() < 1e-6


def test_redpan_sliding_reads_a_record_of_the_window_length_once():
    L = 9000
    wf = _record(L, seed=2)
    p, s, d = native.sliding_inference_redpan(_Handle(L), wf, "cpu")
    assert np.abs(p - per_channel_norm(wf.T)[0]).max() < 1e-5  # the single window, unweighted
    assert np.abs(d - 1.0).max() < 1e-6
