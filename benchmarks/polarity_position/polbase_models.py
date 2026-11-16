"""Model loading and preprocessing for the two published polarity baselines.

Both models run in TensorFlow/Keras with the authors' released weights:

* Ross, Meier & Hauksson (2018) first-motion CNN (SCEDC release
  ``model_fm.json`` + ``model_fm_best.hdf5``, Keras 2.0.6). The released file
  wraps the network in the Keras 2.0 multi-GPU template (3 ``Lambda`` batch
  slices -> shared ``Sequential`` -> legacy ``Merge`` concat on the batch axis).
  The ``Lambda`` bytecode and the legacy ``Merge`` layer do not load in modern
  Keras, so the shared inner ``Sequential`` is rebuilt from the official JSON
  config verbatim and its weights are copied by layer name from the official
  HDF5. The wrapper only splits and re-joins the batch, so per-record outputs
  are those of the inner network.
* DiTingMotion (Zhao et al., 2023; GitHub mingzhaochina/DiTing-FOCALFLOW,
  ``models/DiTingMotionJul.hdf5``, Keras 2.3.0-tf). Loaded with
  ``tf.keras.models.load_model(path, compile=False)`` exactly as the authors'
  ``4_DiTingMotion_on_ridgecrest.py`` does.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
from scipy import signal

# --------------------------------------------------------------------------
# Ross et al. (2018)
# --------------------------------------------------------------------------
ROSS_FS = 100.0  # Hz, all data down-sampled to 100 Hz
ROSS_NPTS = 400  # 4 s window centred on the P arrival
ROSS_HALF = ROSS_NPTS // 2
ROSS_CLASSES = ("up", "down", "unknown")  # softmax order; verified on the
#   released test set (Y==0: 586,018 = Table 2 "Up", Y==1: 277,133 = "Down",
#   Y==2: 1,489,903 = "Unknown").


def build_ross(model_json: str, weights_h5: str):
    """Rebuild the Ross FM network from the official JSON and HDF5 files."""
    import tensorflow as tf

    with open(model_json) as fh:
        cfg = json.load(fh)
    seq_cfg = [l for l in cfg["config"]["layers"] if l["class_name"] == "Sequential"]
    assert len(seq_cfg) == 1
    layers_cfg = seq_cfg[0]["config"]
    model = tf.keras.Sequential(name="ross2018_fm")
    for i, lc in enumerate(layers_cfg):
        c = dict(lc["config"])
        c.pop("batch_input_shape", None)
        c.pop("dtype", None)
        cls = getattr(tf.keras.layers, lc["class_name"])
        layer = cls.from_config(c)
        if i == 0:
            model.add(tf.keras.Input(shape=(ROSS_NPTS, 1)))
        model.add(layer)

    order = {
        "Conv1D": ["kernel:0", "bias:0"],
        "Dense": ["kernel:0", "bias:0"],
        "BatchNormalization": ["gamma:0", "beta:0", "moving_mean:0", "moving_variance:0"],
    }
    n_set = 0
    with h5py.File(weights_h5, "r") as f:
        g = f["model_weights"]["sequential_1"]
        for layer in model.layers:
            kind = type(layer).__name__
            if kind not in order:
                continue
            w = [np.asarray(g[layer.name][k]) for k in order[kind]]
            layer.set_weights(w)
            n_set += 1
    assert n_set == 11, n_set  # 3 conv + 3 dense + 5 BN
    return model


def ross_filter_sos(kind: str = "hp1", fs: float = ROSS_FS):
    """Causal Butterworth filter, ObsPy defaults (4 corners, zerophase=False).

    ``hp1`` (default): 1 Hz high-pass. This is what the released SCEDC
    training/test windows contain: raw SCEDC waveforms, linearly detrended and
    high-passed this way, reproduce the released windows with correlation
    1.0000 (15 of 15 records checked). ``bp1-20``: the 1-20 Hz band-pass that
    the paper text (Section 3.1) describes; kept as a sensitivity variant.
    """
    fe = 0.5 * fs
    if kind == "hp1":
        return signal.iirfilter(4, 1.0 / fe, btype="highpass", ftype="butter", output="sos")
    if kind == "bp1-20":
        return signal.iirfilter(
            4, [1.0 / fe, 20.0 / fe], btype="band", ftype="butter", output="sos"
        )
    raise ValueError(kind)


def ross_preprocess_trace(
    z: np.ndarray, p_idx: int, kind: str = "hp1", fs: float = ROSS_FS
) -> np.ndarray:
    """Vertical trace -> one 400-sample model input.

    Linear detrend over the whole record, causal Butterworth filter
    (``ross_filter_sos``), 4 s window centred on the P sample [p-200, p+200),
    divided by its peak absolute amplitude.
    """
    x = signal.detrend(np.asarray(z, dtype=np.float64), type="linear")
    x = signal.sosfilt(ross_filter_sos(kind, fs), x)
    w = window(x, p_idx - ROSS_HALF, ROSS_NPTS)
    return peak_normalise(w)


# --------------------------------------------------------------------------
# DiTingMotion (Zhao et al., 2023)
# --------------------------------------------------------------------------
DT_NPTS = 128  # samples; slice [P-0.64 s, P+0.64 s) at 100 Hz
DT_HALF = 64  # P sample sits at index 64
DT_POL_CLASSES = ("up", "down", "unknown")  # T0D*: U, D, x
DT_CLA_CLASSES = ("impulsive", "emergent", "unknown")  # T1D*: I, E, x


def load_ditingmotion(h5_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(h5_path, compile=False)


def ditingmotion_preprocess_trace(z: np.ndarray, p_idx: int, norm: str = "std") -> np.ndarray:
    """Replicates 4_DiTingMotion_on_ridgecrest.py for one vertical trace.

    On the whole record (ObsPy, as the official script): detrend('demean'),
    detrend('linear'), taper(0.001). Slice 128 samples with the P sample at
    index 64 (the script's ``slice(p - 0.64 s, p + 0.64 s)[0:128]``).
    Channel 0 = slice minus its mean, divided by its std (``norm='std'``, the
    official script). Channel 1 = sign of the first difference of channel 0
    from index 64 on, written to indices 65..127 (zero before). Returns
    (128, 2) float32.

    ``norm='maxabs'`` (sensitivity variant, not the official script): channel
    0 = slice divided by its peak absolute amplitude, no demean, i.e. the
    scaling of the released SCSN-FMP windows the model was partly trained on.
    """
    from obspy import Trace

    tr = Trace(np.asarray(z, dtype=np.float64))
    tr.stats.sampling_rate = 100.0
    tr.detrend("demean")
    try:
        tr.detrend(type="linear")
    except Exception:
        tr.detrend(type="constant")
    tr.taper(0.001)
    w = window(tr.data, p_idx - DT_HALF, DT_NPTS)
    out = np.zeros((DT_NPTS, 2), dtype=np.float64)
    out[:, 0] = w
    if np.max(out[:, 0]) == 0:
        return out.astype(np.float32)
    if norm == "std":
        out[:, 0] -= np.mean(out[:, 0])
        sd = np.std(out[:, 0])
        if sd == 0:
            return out.astype(np.float32)
        out[:, 0] /= sd
    elif norm == "maxabs":
        out[:, 0] /= np.max(np.abs(out[:, 0]))
    else:
        raise ValueError(norm)
    out[DT_HALF + 1 :, 1] = np.sign(np.diff(out[DT_HALF:, 0]))
    return out.astype(np.float32)


def ditingmotion_outputs(pred: dict) -> tuple[np.ndarray, np.ndarray]:
    """Average the four side outputs as the official script does."""
    pol = (pred["T0D0"] + pred["T0D1"] + pred["T0D2"] + pred["T0D3"]) / 4.0
    cla = (pred["T1D0"] + pred["T1D1"] + pred["T1D2"] + pred["T1D3"]) / 4.0
    return np.asarray(pol), np.asarray(cla)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def window(x: np.ndarray, start: int, n: int) -> np.ndarray:
    """x[start:start+n], zero-padded where the window leaves the record."""
    out = np.zeros(n, dtype=np.float64)
    a, b = max(start, 0), min(start + n, len(x))
    if b > a:
        out[a - start : b - start] = x[a:b]
    return out


def peak_normalise(w: np.ndarray) -> np.ndarray:
    m = np.max(np.abs(w))
    return (w / m if m > 0 else w).astype(np.float32)
