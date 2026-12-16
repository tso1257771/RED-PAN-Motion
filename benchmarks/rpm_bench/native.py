"""Sliding-window inference over whole records: the common protocol of Table III and Fig. 3.

Every model reads each whole record in windows of its own length that slide with the scheme of
its release. The last window is aligned to the record end, and a record shorter than the window
(the 60 s STEAD records for the 90 s models) is read in one window and followed by zeros, or by
the median of each component of the preprocessed record when ``rpm_bench.static.EDGES`` is
"extend" or "line" (``record_windows``).

SeisBench PhaseNet / EQTransformer (``sliding_inference``): the scheme of ``model.annotate`` with
the released arguments of the weights (``released_annotate_args``: the class defaults of
``_annotate_args`` superseded by the ``default_args`` of the weights' metadata, as ``annotate``
resolves them). Windows of ``in_samples`` at a stride of ``in_samples - overlap`` from the record
start (``WaveformModel._cut_fragments_array``), each window through ``annotate_batch_pre``, the
network and ``annotate_batch_post``, which blinds ``blinding`` samples at both ends of the window;
the windows are stacked by their mean (``stacking="avg"``) or maximum (``"max"``) over the samples
that are not blinded (``WaveformModel._stack_predictions_array``). The PhaseNet weights specify an
overlap of 1500 samples, a blinding of 250 and the mean; the EQTransformer weights 3000, 500 and
the maximum. The blinding removes a window end where another window covers the samples. At the
two ends of a record no other window does, so there the record keeps the prediction of the window
that reads it, unblinded, which is how the SeisBench benchmark scores a record of the window
length (one direct model call); ``annotate`` itself returns nothing there, and a 60 s STEAD record
is one EQTransformer window with 17% of the held-out P arrivals inside its first 5 s.
``tests/test_sliding.py`` checks the output against ``model.annotate``: on some record lengths
``annotate`` reads one sample fewer than the ObsPy stream holds (the end-time rounding of
``stream_to_array``), so its last window starts one sample earlier than the loop's, which reads
every sample of the record; on the samples ``annotate`` read, the two agree exactly.

The RED-PAN models (``sliding_inference_redpan``): the scheme of the release predictor's sliding
mode (``REDPANPredictor._sliding_window_predict``). Windows of the model length at a step of
``REDPAN_STEP_SEC`` (10 s) from the record start, each window z-scored per channel as in training
(``per_channel_norm``); the 90 s models also get the window's vertical component scaled by its
maximum absolute value as ``z_raw`` (it feeds only the polarity head). The outputs are added with
the release's Gaussian position weights (``create_gaussian_weights``, sigma = window / 6) and
divided by the weight sum. The release also pads both ends of a trace with noise matched to its
spectrum before sliding; the benchmark does not, so that every model reads the record's own
samples only.

Until 2026-10-30 the revision runs slid every model at a 50% overlap with a plain average over
the overlaps and no blinding (the loop of the first submission's ``benchmark_seisbench_native.py``),
which understates a model whose label lies at a window edge of that grid, as most RoSE P labels
(at 30.0 s) do.

Picks: ``find_peaks`` (height >= 0.1, >= 0.5 s apart); the scored pick is the highest peak inside
the tolerance window around the label. Detection: EQTransformer's detection head and the RED-PAN
detector; PhaseNet has none, so max(P, S) is used. Picks and the detection term are searched
without the first and last ``EDGE_SEC`` (2 s) of each record, for every model
(``rpm_bench.picks.record_picks``); the rows also keep the probabilities of a search over the whole
record (``P_pick_prob_all``, ``S_pick_prob_all``, ``mask_peak_all``) and the record length
(``record_sec``). The SeisBench baselines get the channels in the ``component_order`` of their
weights (Z, N, E for the STEAD and INSTANCE weights); the first submission passed the records' own
E, N, Z order (``component_order="ENZ"``, ``run_native.py --legacy-channel-order``).
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import seisbench.models as sbm
import torch
from redpan_motion.utils.waveform import create_gaussian_weights

from . import static
from .constants import EDGE_SEC, SENTINEL
from .picks import (  # noqa: F401  (re-exported)
    MIN_PROB,
    PEAK_MIN_DIST,
    SR,
    best_peak_near,
    detection_peak,
    record_picks,
)
from .static import accepts_z_raw, per_channel_norm

DATA_ORDER = "ENZ"  # channel order of the records (rpm_bench.datasets)
REDPAN_STEP_SEC = 10.0  # the release predictor's ``pred_interval_sec``


def channel_index(component_order: str) -> list[int]:
    """Rows of an (E, N, Z) record in the order ``component_order`` (for example "ZNE")."""
    if sorted(component_order) != sorted(DATA_ORDER):
        raise ValueError(f"component order {component_order!r} is not a permutation of ENZ")
    return [DATA_ORDER.index(c) for c in component_order]


def window_offsets(T: int, L: int, stride: int) -> list[int]:
    """Start samples of windows of ``L`` every ``stride`` samples from the record start, plus a
    last window aligned to the record end when the grid does not reach it; one window at 0 when
    the record is not longer than the window. This is the grid of SeisBench's
    ``_cut_fragments_array`` (stride ``in_samples - overlap``) and of the release predictor's
    sliding mode (stride ``REDPAN_STEP_SEC``)."""
    if T <= L:
        return [0]
    offsets = list(range(0, T - L + 1, stride))
    if offsets[-1] + L < T:
        offsets.append(T - L)
    return offsets


def record_windows(wf_3T: np.ndarray, offsets: list[int], L: int) -> np.ndarray:
    """The windows ``(n, C, L)`` of a preprocessed record ``(C, T)`` that start at ``offsets``.
    Only a record shorter than ``L`` leaves part of its one window empty: zeros under
    ``rpm_bench.static.EDGES`` "taper" (the runs of October 2026), the median of each component of
    the record under "extend" and "line"."""
    C, T = wf_3T.shape
    wins = np.zeros((len(offsets), C, L), dtype=np.float32)
    if T < L and static.EDGES != "taper":
        wins[:] = np.median(wf_3T, axis=1).astype(np.float32)[None, :, None]
    for k, off in enumerate(offsets):
        seg = wf_3T[:, off : min(off + L, T)]
        wins[k, :, : seg.shape[1]] = seg
    return wins


def released_annotate_args(model) -> dict:
    """The ``annotate`` arguments of a SeisBench model with its released weights: the class
    defaults of ``_annotate_args`` superseded by the ``default_args`` of the weights' metadata,
    which is how ``WaveformModel.annotate`` resolves them (``_argdict_get_with_default``)."""
    args = {key: default for key, (_, default) in model._annotate_args.items()}
    args.update(model.default_args)
    return args


@functools.lru_cache(maxsize=None)
def gaussian_weights(L: int) -> np.ndarray:
    """The release predictor's position weights for a window of ``L`` samples (read only)."""
    return create_gaussian_weights(L).astype(np.float32)


@torch.no_grad()
def sliding_inference_redpan(handle, wf_TC: np.ndarray, device: str, batch_size: int = 32):
    """(P, S, detector) of a RED-PAN model over a whole preprocessed record ``(T, 3)`` with the
    sliding scheme of the release predictor (module docstring): windows of ``handle.in_samples``
    every ``REDPAN_STEP_SEC``, the last aligned to the record end, each z-scored per channel
    (``per_channel_norm``) with the vertical component scaled by its maximum absolute value as
    ``z_raw`` for the 90 s models, and the outputs added with the Gaussian position weights and
    divided by the weight sum.
    """
    T = wf_TC.shape[0]
    L = handle.in_samples
    net = handle.backbone.inner
    wf_3T = wf_TC.T.astype(np.float32, copy=False)
    offsets = window_offsets(T, L, int(round(REDPAN_STEP_SEC * SR)))
    weights = gaussian_weights(L)
    wins = record_windows(wf_3T, offsets, L)
    z = wins[:, 2:3, :].copy()
    zmax = np.max(np.abs(z), axis=2, keepdims=True)
    z = np.where(zmax > 1e-9, z / np.where(zmax > 1e-9, zmax, 1.0), z)
    x = per_channel_norm(wins)
    use_zraw = accepts_z_raw(net)
    acc = np.zeros((3, T), dtype=np.float32)  # P, S, detector
    wsum = np.zeros(T, dtype=np.float32)
    for b in range(0, len(offsets), batch_size):
        xb = torch.from_numpy(x[b : b + batch_size]).to(device)
        if use_zraw:
            out = net(xb, z_raw=torch.from_numpy(z[b : b + batch_size]).to(device))
        else:
            out = net(xb)
        pk = out[0].float().cpu().numpy()  # (B, 3, L) softmax(P, S, N)
        dt = out[-1].float().cpu().numpy()  # (B, 2, L) softmax(earthquake, noise)
        for j, off in enumerate(offsets[b : b + batch_size]):
            end = min(off + L, T)
            w = weights[: end - off]
            acc[0, off:end] += pk[j, 0, : end - off] * w
            acc[1, off:end] += pk[j, 1, : end - off] * w
            acc[2, off:end] += dt[j, 0, : end - off] * w
            wsum[off:end] += w
    m = wsum > 0
    acc[:, m] /= wsum[m]
    return acc[0], acc[1], acc[2]


@torch.no_grad()
def sliding_inference(model, wf_TC: np.ndarray, kind: str, device: str, component_order=None):
    """(P, S, third) of a SeisBench model over a whole preprocessed record ``(T, 3)`` with the
    sliding scheme of ``model.annotate`` and the released arguments of its weights (module
    docstring). ``kind`` is "phasenet" (third = N) or "eqt" (third = the detection head).

    The (E, N, Z) record is passed in ``component_order`` (default: the model's own
    ``component_order``, Z, N, E for the SeisBench STEAD and INSTANCE weights). A window end is
    blinded where another window covers it; the record ends keep the unblinded prediction of the
    window that reads them.
    """
    T = wf_TC.shape[0]
    L = model.in_samples
    args = released_annotate_args(model)
    overlap = args["overlap"]
    if overlap < 1:  # a fraction of the window (WaveformModel._get_overlap)
        overlap = int(overlap * L)
    offsets = window_offsets(T, L, L - overlap)
    order = channel_index(component_order or model.component_order)
    wf_3T = wf_TC.T[order].astype(np.float32, copy=False)
    wins = record_windows(wf_3T, offsets, L)

    x = model.annotate_batch_pre(torch.from_numpy(wins).to(device), args)
    out = model(x)
    # (n_win, L, labels): the window outputs unblinded, and with the blinded samples of each
    # window set to NaN (annotate_batch_post may blind in place, hence the clone)
    unblinded = {**args, "blinding": (0, 0)}
    raw = model.annotate_batch_post(_clone(out), None, unblinded).float().cpu().numpy()
    pred = model.annotate_batch_post(out, None, args).float().cpu().numpy()
    labels = list(model.labels)
    third = "N" if kind == "phasenet" else "Detection"
    cols = [labels.index("P"), labels.index("S"), labels.index(third)]

    stack = np.full((len(offsets), T, 3), np.nan, dtype=np.float32)
    own = np.full((len(offsets), T, 3), np.nan, dtype=np.float32)
    for k, off in enumerate(offsets):
        n = min(L, T - off)
        stack[k, off : off + n] = pred[k, :n][:, cols]
        own[k, off : off + n] = raw[k, :n][:, cols]
    stacking = str(args["stacking"]).lower()
    if stacking not in ("avg", "max"):
        raise ValueError(f"unknown stacking {stacking!r}")
    reduce = np.nanmean if stacking == "avg" else np.nanmax
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # samples that every window blinds
        merged = reduce(stack, axis=0)
        ends = np.isnan(merged)  # the record ends: blinded by the only window that reads them
        merged[ends] = reduce(own, axis=0)[ends]
    merged = np.nan_to_num(merged, nan=0.0)
    return merged[:, 0], merged[:, 1], merged[:, 2]


def _clone(out):
    """A copy of a model output (a tensor, or a tuple of tensors as EQTransformer returns)."""
    if isinstance(out, (tuple, list)):
        return type(out)(t.clone() for t in out)
    return out.clone()


def process_trace(
    model_name: str, model, wf_TC, info, device, edge_sec: float = EDGE_SEC, component_order=None
) -> dict:
    """One record -> one row in the static-run schema (see run_native.py). ``model`` is a SeisBench
    model for the baselines, or a ``rpm_bench.models.ModelHandle`` for the RED-PAN models;
    ``component_order`` overrides the channel order of a baseline (``sliding_inference``)."""
    co = component_order
    if hasattr(model, "is_redpan60"):  # RED-PAN models: detector = their mask
        p_prob, s_prob, det_arr = sliding_inference_redpan(model, wf_TC, device)
    elif model_name.startswith("PHASENET_SB"):
        p_prob, s_prob, n_prob = sliding_inference(model, wf_TC, "phasenet", device, co)
        det_arr = np.maximum(p_prob, s_prob)  # PhaseNet has no detector
    elif model_name.startswith("EQT_SB"):
        p_prob, s_prob, det_arr = sliding_inference(model, wf_TC, "eqt", device, co)
    else:
        raise ValueError(model_name)

    pk = record_picks(info, p_prob, s_prob, edge_sec)
    # Detection: highest find_peaks peak of the detection curve (its maximum when it has none)
    det, n_det = detection_peak(det_arr, edge_sec)
    det_all, _ = detection_peak(det_arr, 0.0)
    lab_p, lab_s = info["labelP_sec"], info["labelS_sec"]
    row = dict(
        evid=info["evid"],
        label_type=info["label_type"],
        mode="static_native",
        model=model_name,
        labelP_sec=lab_p,
        labelS_sec=lab_s,
        ps_diff_sec=(lab_s - lab_p) if (lab_p >= 0 and lab_s >= 0) else SENTINEL,
        polarity_label=info.get("polarity_label", ""),
        n_triggers=n_det,
        trigger_idx=0,
        trigger_on_sec=SENTINEL,
        trigger_off_sec=SENTINEL,
        mask_peak=det,
        mask_mean=det,
        P_pick_sec=pk["P_pick_sec"],
        P_pick_prob=pk["P_pick_prob"],
        S_pick_sec=pk["S_pick_sec"],
        S_pick_prob=pk["S_pick_prob"],
        polarity_at_P=float("nan"),  # not scored here
        P_residual_sec=pk["P_residual_sec"],
        S_residual_sec=pk["S_residual_sec"],
        record_sec=pk["record_sec"],
    )
    if edge_sec > 0:
        row.update(
            edge_sec=edge_sec,
            P_pick_prob_all=pk["P_pick_prob_all"],
            S_pick_prob_all=pk["S_pick_prob_all"],
            mask_peak_all=det_all,
        )
    return row


def load_model(model_spec: str, device: str):
    """model_spec: 'phasenet:stead' or 'eqt:stead'."""
    kind, tag = model_spec.split(":", 1)
    kind = kind.lower()
    if kind == "phasenet":
        m = sbm.PhaseNet.from_pretrained(tag)
        out_name = f"PHASENET_SB_{tag.upper()}"
    elif kind == "eqt":
        m = sbm.EQTransformer.from_pretrained(tag)
        out_name = f"EQT_SB_{tag.upper()}"
    else:
        raise ValueError(f"unknown kind {kind!r}")
    m.eval()
    m.to(device)
    return m, out_name
