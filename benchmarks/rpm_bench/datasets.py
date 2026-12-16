"""Record iterators for the static runs. Copied from the benchmark harness that produced the
manuscript numbers (``benchmark_unified_filt.py``); only the data locations and the input filter
are now arguments instead of hard-coded paths and environment variables, and missing inputs are
reported instead of being skipped silently. Which records are read is unchanged.

Each iterator yields ``(wf, info)``: the preprocessed record ``(T, 3)`` (E, N, Z) and
``info = {evid, label_type, labelP_sec, labelS_sec, polarity_label}``.
"""

from __future__ import annotations

import ast as _ast
import logging
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import firwin, lfilter, minimum_phase

from .constants import DT, SENTINEL
from .static import preprocess_array, restore_taper

log = logging.getLogger(__name__)


def _load_stead_test_ids(test_ids_path: Path) -> set[str]:
    """Load the pre-defined STEAD test trace_name set from test.npy."""
    # test.npy of the STEAD release is an object array of trace names, so it needs
    # allow_pickle; check its md5 (README, Data) before loading a copy from elsewhere.
    arr = np.load(test_ids_path, allow_pickle=True)
    return set(arr.tolist())


def iter_stead_eq(
    merge_csv: Path,
    merge_hdf5: Path,
    max_eq: int = 0,
    test_only: bool = True,
    filt: str = "bp145",
    evids: set[str] | None = None,
) -> Iterable[tuple[np.ndarray, dict]]:
    df = pd.read_csv(merge_csv, low_memory=False)
    eq = df[df["trace_category"] == "earthquake_local"]
    if test_only:
        ids = _load_stead_test_ids(Path(merge_csv).parent / "test.npy")
        eq = eq[eq["trace_name"].isin(ids)]
    if evids is not None:
        eq = eq[eq["trace_name"].astype(str).isin(evids)]
    n = 0
    with h5py.File(merge_hdf5, "r") as hf:
        for _, row in eq.iterrows():
            if max_eq and n >= max_eq:
                break
            tn = str(row["trace_name"])
            try:
                wf = np.array(hf["data"][tn]).astype(np.float32)
                p = int(round(float(row["p_arrival_sample"])))
                s = int(round(float(row["s_arrival_sample"])))
            except (KeyError, TypeError, ValueError):
                continue
            if wf.shape != (6000, 3) or not (0 <= p < s < 6000):
                continue
            yield (
                preprocess_array(wf, filt=filt),
                dict(
                    evid=tn,
                    label_type="earthquake",
                    labelP_sec=p * DT,
                    labelS_sec=s * DT,
                    polarity_label="",
                ),
            )
            n += 1


def iter_stead_noise(
    merge_csv: Path,
    merge_hdf5: Path,
    max_noise: int = 0,
    test_only: bool = True,
    filt: str = "bp145",
) -> Iterable[tuple[np.ndarray, dict]]:
    df = pd.read_csv(merge_csv, low_memory=False)
    nz = df[df["trace_category"] == "noise"]
    if test_only:
        ids = _load_stead_test_ids(Path(merge_csv).parent / "test.npy")
        nz = nz[nz["trace_name"].isin(ids)]
    n = 0
    with h5py.File(merge_hdf5, "r") as hf:
        for _, row in nz.iterrows():
            if max_noise and n >= max_noise:
                break
            tn = str(row["trace_name"])
            try:
                wf = np.array(hf["data"][tn]).astype(np.float32)
            except KeyError:
                continue
            if wf.shape != (6000, 3):
                continue
            yield (
                preprocess_array(wf, filt=filt),
                dict(
                    evid=tn,
                    label_type="noise",
                    labelP_sec=SENTINEL,
                    labelS_sec=SENTINEL,
                    polarity_label="",
                ),
            )
            n += 1


def iter_stead_noise_test(
    noise_dir: Path, crop_start: int = 0, max_noise: int = 0, filt: str = "bp145"
) -> Iterable[tuple[np.ndarray, dict]]:
    """STEAD test noise from the 90 s archive. ``crop_start=3000`` yields the
    original 60 s trace (for 60 s models and SeisBench baselines); 0 yields all 9,000.
    The crop is applied before preprocessing, as for a native 60 s STEAD trace."""
    c0 = int(crop_start)
    md = pd.read_csv(Path(noise_dir) / "STEAD_dataset_90s_noise_test_metadata.csv")
    with h5py.File(Path(noise_dir) / "STEAD_dataset_90s_noise_test.h5", "r") as hf:
        ds = hf["noise/test/waveforms"]
        for n, row in enumerate(md.itertuples(index=False)):
            if max_noise and n >= max_noise:
                break
            wf = ds[int(row.hdf5_index)][:, c0:].T.astype(np.float32)  # (T, 3) E, N, Z
            yield (
                preprocess_array(wf, filt=filt),
                dict(
                    evid=str(row.sample_id).removeprefix("noise_"),
                    label_type="noise",
                    labelP_sec=SENTINEL,
                    labelS_sec=SENTINEL,
                    polarity_label="",
                ),
            )


def iter_geonet_eq(
    data_root: Path,
    max_eq: int = 0,
    filt: str = "bp145",
) -> Iterable[tuple[np.ndarray, dict]]:
    """Yield GeoNet test earthquake traces. Waveforms are (T, 3) float32 with
    T variable (~27000 samples = 270 s). p_sample/s_sample are absolute sample
    indices into the loaded waveform."""
    meta_csv = data_root / "metadata.csv"
    df = pd.read_csv(meta_csv, low_memory=False)
    n = 0
    for _, row in df.iterrows():
        if max_eq and n >= max_eq:
            break
        tn = str(row["trace_name"])
        npy_path = data_root / "waveforms" / f"{tn}.npy"
        try:
            wf = np.load(npy_path).astype(np.float32)
            p = int(row["p_sample"])
            s = int(row["s_sample"])
        except (OSError, FileNotFoundError, KeyError, TypeError, ValueError):
            continue
        if wf.ndim != 2 or wf.shape[1] != 3 or not (0 <= p < s < wf.shape[0]):
            continue
        yield (
            preprocess_array(wf, filt=filt),
            dict(
                evid=tn,
                label_type="earthquake",
                labelP_sec=p * DT,
                labelS_sec=s * DT,
                polarity_label="",
            ),
        )
        n += 1


def iter_geonet_noise(
    data_root: Path,
    max_noise: int = 0,
    apply_taper_fix: bool = True,
    filt: str = "bp145",
) -> Iterable[tuple[np.ndarray, dict]]:
    """Yield GeoNet test noise traces (~12000 samples = 120 s).

    GeoNet noise traces ship with a Tukey-style amplitude envelope already
    baked in (sample 0 ≈ 1e-9; mid-trace ≈ 1e-4). Under sliding inference
    this onset-shaped rise mimics a P arrival and triggers the model.
    With ``apply_taper_fix=True`` (default), the tapered edges are detected
    and replaced with spectrum-matched noise from the un-tapered middle
    *after* ``preprocess_array`` (post-bandpass)."""
    meta_csv = data_root / "metadata_noise.csv"
    df = pd.read_csv(meta_csv, low_memory=False)
    n = 0
    for _, row in df.iterrows():
        if max_noise and n >= max_noise:
            break
        tn = str(row["trace_name"])
        npy_path = data_root / "noise_waveforms" / f"{tn}.npy"
        try:
            wf = np.load(npy_path).astype(np.float32)
        except (OSError, FileNotFoundError):
            continue
        if wf.ndim != 2 or wf.shape[1] != 3:
            continue
        wf_pre = preprocess_array(wf, filt=filt)
        if apply_taper_fix:
            wf_pre = restore_taper(wf_pre)
        yield (
            wf_pre,
            dict(
                evid=tn,
                label_type="noise",
                labelP_sec=SENTINEL,
                labelS_sec=SENTINEL,
                polarity_label="",
            ),
        )
        n += 1


ROSE_COLS = [
    "trace_name",
    "trace_name_original",
    "trace_npts",
    "trace_sampling_rate_hz",
    "trace_component_order",
    "trace_p_arrival_sample",
    "trace_s_arrival_sample",
    "trace_p_status",
    "trace_s_status",
    "split",
]


def rose_records(rose_root: Path, split: str = "test") -> pd.DataFrame:
    """Earthquake traces of a RoSE split that have both a P and an S label, in file order.

    Reads the released SeisBench files (``chunks``, ``metadata<chunk>.csv``) of
    10.5281/zenodo.23681945. The noise chunks (``noise<year>``) belong to no split and are skipped.
    Adds ``chunk`` and ``evid``: ``trace_name_original`` (``<year>_<event>_<NET.STA.LOC.CH>``), or
    ``trace_name`` for a trace stored under its own name, whose ``trace_name_original`` is empty.
    ``trace_p_status`` and ``trace_s_status`` say whether a label is an analyst pick (``manual``) or
    was set by the RED-PAN 60 s release of 2024 (``repick``). The released test split has 27,309
    such traces from 2,950 events; the 96 test traces whose P label lies outside the trace all lack
    the S label, so none is among them.
    """
    root = Path(rose_root)
    if not (root / "chunks").is_file():
        raise FileNotFoundError(f"{root / 'chunks'} not found; check config key rose_root")
    chunks = [c for c in (root / "chunks").read_text().split() if not c.startswith("noise")]
    parts = []
    for c in chunks:
        md = pd.read_csv(root / f"metadata{c}.csv", usecols=ROSE_COLS, low_memory=False)
        md = md[
            (md["split"] == split)
            & md.trace_p_arrival_sample.notna()
            & md.trace_s_arrival_sample.notna()
        ]
        parts.append(md.assign(chunk=c))
    df = pd.concat(parts, ignore_index=True)
    df["evid"] = df.trace_name_original.fillna(df.trace_name).astype(str)
    return df


def _seisbench_trace(h5, name: str) -> np.ndarray:
    """Samples ``(channels, T)`` of one SeisBench trace: ``bucket<k>$<row>,:<c>,:<n>`` or a dataset
    stored under the trace's own name."""
    if "$" not in name:
        return h5["data"][name][()]
    bucket, loc = name.split("$")
    idx = []
    for part in loc.split(","):
        if ":" in part:
            a, b = part.split(":")
            idx.append(slice(int(a) if a else None, int(b) if b else None))
        else:
            idx.append(int(part))
    return h5["data"][bucket][tuple(idx)]


def iter_rose_eq(
    rose_root: Path,
    max_eq: int = 0,
    filt: str = "bp145",
    split: str = "test",
    evids: set[str] | None = None,
) -> Iterable[tuple[np.ndarray, dict]]:
    """Whole RoSE traces with both labels (``rose_records``), reordered from the released Z, N, E to
    E, N, Z. ``evids`` keeps only the records named. A trace that is not 100 Hz, has no three
    channels, has labels outside the trace or holds a non-finite sample is skipped and counted in a
    warning (122 BH traces of the released test split end in +-inf, which any normalization turns
    into NaN)."""
    df = rose_records(rose_root, split)
    if evids is not None:
        df = df[df.evid.isin(evids)]
    n = n_skip = 0
    for chunk, rows in df.groupby("chunk", sort=False):
        with h5py.File(Path(rose_root) / f"waveforms{chunk}.hdf5", "r") as h5:
            for row in rows.itertuples(index=False):
                if max_eq and n >= max_eq:
                    break
                wf = _seisbench_trace(h5, row.trace_name)
                order = str(row.trace_component_order)
                p, s = int(row.trace_p_arrival_sample), int(row.trace_s_arrival_sample)
                if (
                    float(row.trace_sampling_rate_hz) != 1.0 / DT
                    or sorted(order) != sorted("ENZ")
                    or wf.shape[0] != 3
                    or not (0 <= p < s < wf.shape[1])
                    or not np.isfinite(wf).all()
                ):
                    n_skip += 1
                    continue
                wf = wf[[order.index(c) for c in "ENZ"]].T.astype(np.float32)  # (T, 3) E, N, Z
                yield (
                    preprocess_array(wf, filt=filt),
                    dict(
                        evid=row.evid,
                        label_type="earthquake",
                        labelP_sec=p * DT,
                        labelS_sec=s * DT,
                        polarity_label="",
                    ),
                )
                n += 1
        if max_eq and n >= max_eq:
            break
    if n_skip:
        log.warning(
            "RoSE: skipped %d of %d traces (sampling rate, channels, labels or non-finite samples)",
            n_skip,
            len(df),
        )


ROSE_NOISE_COLS = [
    "trace_name",
    "trace_name_original",
    "trace_sampling_rate_hz",
    "trace_component_order",
    "split",
]
ROSE_NOISE_NPTS = 10000  # every RoSE noise window is 100 s at 100 Hz


def rose_noise_records(rose_root: Path, split: str = "test") -> pd.DataFrame:
    """Noise windows of a RoSE split, in file order: the ``noise<year>`` chunks of data version 3 or
    later, 100 s each, taken before the P arrival of a RoSE event at one of its stations; a window has
    the split of that event. Adds ``chunk`` and ``evid``: ``trace_name_original``
    (``<year>_<event>_<NET.STA.LOC.CH>_pre100`` or ``_pre200``), which is unique."""
    root = Path(rose_root)
    if not (root / "chunks").is_file():
        raise FileNotFoundError(f"{root / 'chunks'} not found; check config key rose_root")
    chunks = [c for c in (root / "chunks").read_text().split() if c.startswith("noise")]
    if not chunks:
        raise FileNotFoundError(f"no noise chunks in {root / 'chunks'} (they came with data version 3)")
    parts = []
    for c in chunks:
        md = pd.read_csv(root / f"metadata{c}.csv", usecols=ROSE_NOISE_COLS, low_memory=False)
        parts.append(md[md["split"] == split].assign(chunk=c))
    df = pd.concat(parts, ignore_index=True)
    if df.trace_name_original.isna().any() or not df.trace_name_original.is_unique:
        raise ValueError(f"RoSE noise: trace_name_original is empty or repeated in {root}")
    df["evid"] = df.trace_name_original.astype(str)
    return df


def iter_rose_noise(
    rose_root: Path,
    max_noise: int = 0,
    filt: str = "bp145",
    split: str = "test",
    window_s: float = 60.0,
) -> Iterable[tuple[np.ndarray, dict]]:
    """RoSE noise windows of a split (``rose_noise_records``), each cut to its middle ``window_s``
    seconds before preprocessing (default 60: 20 to 80 s, the part that all four screening pickers
    covered and the cut of the RoSE benchmark) and reordered from the released Z, N, E to E, N, Z. A
    window that is not 100 Hz or 100 s, has no three channels or holds a non-finite sample in the
    cut is skipped and counted in a warning."""
    npts = int(round(window_s / DT))
    if not 0 < npts <= ROSE_NOISE_NPTS:
        raise ValueError(f"window_s must be in (0, {ROSE_NOISE_NPTS * DT:g}] s")
    c0 = (ROSE_NOISE_NPTS - npts) // 2
    df = rose_noise_records(rose_root, split)
    n = n_skip = 0
    for chunk, rows in df.groupby("chunk", sort=False):
        with h5py.File(Path(rose_root) / f"waveforms{chunk}.hdf5", "r") as h5:
            for row in rows.itertuples(index=False):
                if max_noise and n >= max_noise:
                    break
                wf = _seisbench_trace(h5, row.trace_name)
                order = str(row.trace_component_order)
                if (
                    float(row.trace_sampling_rate_hz) != 1.0 / DT
                    or sorted(order) != sorted("ENZ")
                    or wf.shape != (3, ROSE_NOISE_NPTS)
                    or not np.isfinite(wf[:, c0 : c0 + npts]).all()
                ):
                    n_skip += 1
                    continue
                wf = wf[[order.index(c) for c in "ENZ"], c0 : c0 + npts].T.astype(np.float32)
                yield (
                    preprocess_array(wf, filt=filt),
                    dict(
                        evid=row.evid,
                        label_type="noise",
                        labelP_sec=SENTINEL,
                        labelS_sec=SENTINEL,
                        polarity_label="",
                    ),
                )
                n += 1
        if max_noise and n >= max_noise:
            break
    if n_skip:
        log.warning(
            "RoSE noise: skipped %d of %d windows (sampling rate, length, channels or non-finite "
            "samples)",
            n_skip,
            len(df),
        )


AMBER_RATE_HZ = 2000.0
AMBER_EXTRA = ("2", "3", "4")  # further events in the window of a record


def amber_records(amber_root: Path, split: str = "test") -> pd.DataFrame:
    """The scored records of a split of the AMBER release (``metadata.csv``): its noise records, and
    the earthquake records on which every event has a P pick and a later S pick within the record.
    ``evid`` is ``<event_id>#<station>``; the earthquake records come first, in file order."""
    m = pd.read_csv(Path(amber_root) / "metadata.csv", low_memory=False)
    if not m["trace_sampling_rate_hz"].eq(AMBER_RATE_HZ).all():
        raise ValueError(f"expected every AMBER record at {AMBER_RATE_HZ:g} Hz")
    if not m["trace_component_order"].eq("NEZ").all():
        raise ValueError("expected the AMBER component order N, E, Z")
    addr = m["trace_name"].str.extract(r"^(bucket\d+)\$(\d+),:3,:(\d+)$")
    if addr.isna().to_numpy().any():
        raise ValueError("AMBER trace_name values that are not bucket<n>$<row>,:3,:<npts>")
    m["bucket"], m["bucket_row"], m["npts"] = addr[0], addr[1].astype(int), addr[2].astype(int)
    m["evid"] = m["event_id"].astype(str) + "#" + m["station"].astype(int).astype(str)
    p, s = m["trace_p_arrival_sample"], m["trace_s_arrival_sample"]
    ok = p.ge(0) & s.gt(p) & s.lt(m["npts"])
    for k in AMBER_EXTRA:
        pk, sk = m[f"trace_p{k}_arrival_sample"], m[f"trace_s{k}_arrival_sample"]
        ok &= (pk.isna() & sk.isna()) | sk.gt(pk)
    test = m["split"].eq(split)
    return pd.concat(
        [m[test & m["trace_category"].eq("earthquake") & ok], m[test & m["trace_category"].eq("noise")]],
        ignore_index=True,
    )


def decimate_minimum_phase(x: np.ndarray, down: int) -> np.ndarray:
    """``(C, n)`` low-pass filtered and reduced to every ``down``-th sample. The filter has minimum
    phase, so no energy precedes an arrival. It runs in over the mirror image of the first samples,
    so the output starts at the level of the record."""
    h = firwin(6 * down + 1, 0.8 / down, window=("kaiser", 4.0))
    taps = minimum_phase(np.convolve(h, h), method="homomorphic")
    taps = taps / taps.sum()
    lead = min(len(taps) - 1, x.shape[-1] - 1)
    y = lfilter(taps, 1.0, np.concatenate([x[..., lead:0:-1], x], axis=-1), axis=-1)
    return y[..., lead::down]


def iter_amber(
    amber_root: Path,
    kind: str,
    max_n: int = 0,
    filt: str = "bp145",
    down: int = 1,
    split: str = "test",
) -> Iterable[tuple[np.ndarray, dict]]:
    """AMBER downhole microseismic records (``amber_records``), read as if they were sampled at
    100 Hz: at the released 2 kHz, or decimated by ``down`` (2 gives 1 kHz). Labels and picks are in
    model time, samples / 100. ``kind``: "eq" or "noise"."""
    df = amber_records(amber_root, split)
    df = df[df["trace_category"].eq("noise" if kind == "noise" else "earthquake")]
    df = df.head(max_n) if max_n else df
    with h5py.File(Path(amber_root) / "waveforms.hdf5", "r") as h5:
        for row in df.itertuples(index=False):
            wf = h5["data"][row.bucket][row.bucket_row, :, : row.npts].astype(np.float64)[[1, 0, 2]]
            if down > 1:
                wf = decimate_minimum_phase(wf, down)
            sec = [SENTINEL, SENTINEL]
            if kind != "noise":
                sec = [float(v) / down / 100.0  # not * DT: a pick can lie exactly on the tolerance
                       for v in (row.trace_p_arrival_sample, row.trace_s_arrival_sample)]  # fmt: skip
            yield (
                preprocess_array(np.ascontiguousarray(wf.T, dtype=np.float32), filt=filt),
                dict(
                    evid=row.evid,
                    label_type="noise" if kind == "noise" else "earthquake",
                    labelP_sec=sec[0],
                    labelS_sec=sec[1],
                    polarity_label="",
                ),
            )


def _parse_arrival(s) -> list:
    """Arrival samples of a metadata cell such as ``"[752]"``; ``[]`` if empty or unparsable."""
    if isinstance(s, str) and s.strip():
        try:
            v = _ast.literal_eval(s)
            return v if isinstance(v, list) else [int(v)]
        except (ValueError, SyntaxError):
            return []
    return []


def _pick_split(splits_present: set) -> str:
    """Return preferred split: 'test' if present else 'val' else 'train'."""
    for s in ("test", "val", "train"):
        if s in splits_present:
            return s
    return ""


def _h5_yield_one(h5, csv_row, dataset_label, dt=DT, filt="bp145"):
    """Load one waveform from H5 + CSV row, return (wf, info) or None."""
    try:
        idx = int(csv_row["hdf5_index"])
        cat = str(csv_row["category"])  # may have nested path like "singleEQ/Ponly_ps10_below"
        split = str(csv_row["split"])
        p_list = _parse_arrival(csv_row.get("p_arrival_sample", ""))
        s_list = _parse_arrival(csv_row.get("s_arrival_sample", ""))
    except (KeyError, ValueError, TypeError):
        return None
    h5_path = f"/{cat}/{split}/waveforms"
    if h5_path not in h5:
        return None
    wf3T = h5[h5_path][idx]  # (3, 9000)
    if wf3T.shape != (3, 9000):
        return None
    wf = wf3T.T.astype(np.float32, copy=False)  # (9000, 3)
    p_sample = p_list[0] if p_list else None
    s_sample = s_list[0] if s_list else None
    # the original also tested cat.endswith("noise"), which implies the first test here
    is_noise = ("noise" in cat.split("/")[-1]) or (p_sample is None and s_sample is None)
    if is_noise:
        info = dict(
            evid=str(csv_row.get("sample_id", f"{dataset_label}_{idx}")),
            label_type="noise",
            labelP_sec=SENTINEL,
            labelS_sec=SENTINEL,
            polarity_label="",
        )
    else:
        if (
            p_sample is None
            or s_sample is None
            or not (0 <= p_sample < 9000 and 0 <= s_sample < 9000)
        ):
            return None
        info = dict(
            evid=str(csv_row.get("sample_id", f"{dataset_label}_{idx}")),
            label_type="earthquake",
            labelP_sec=p_sample * dt,
            labelS_sec=s_sample * dt,
            polarity_label="",
        )
    return preprocess_array(wf, filt=filt), info


def iter_h5_dataset(
    root: Path, kind: str, max_n: int = 0, filt: str = "bp145", rows: str | None = None
) -> Iterable[tuple[np.ndarray, dict]]:
    """Yield (preprocessed_wf, info) from a dataset's category H5(s).

    `kind` is "eq" or "noise". For "eq" we pick singleEQ + Ponly + Sonly H5
    files; for "noise" we pick the noise H5 file. We use the test split if
    any contributing file has it, else val.

    A dataset without earthquake files or splits is an error; one without noise files (CEED,
    CREW, ROMPLUS) yields nothing and logs a warning. ``rows`` ("start:stop") slices the split
    of each file before ``max_n`` is applied.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    if kind == "eq":
        patterns = ("*singleEQ.h5", "*singleEQ_zeropad.h5", "*Ponly.h5", "*Sonly.h5")
    elif kind == "noise":
        patterns = ("*noise.h5",)
    else:
        raise ValueError(f"kind must be 'eq' or 'noise', got {kind!r}")

    files = sorted({p for pat in patterns for p in root.glob(pat)})
    if not files:
        msg = f"no {kind} HDF5 files ({', '.join(patterns)}) in {root}"
        if kind == "eq":
            raise FileNotFoundError(msg + "; check config key h5_root / RPM_BENCH_H5_ROOT")
        log.warning("%s; no noise records from this dataset", msg)
        return

    # Decide split: test if any file has it, else val.
    splits_present = set()
    for h5p in files:
        with h5py.File(h5p, "r") as h:
            for top in h.keys():
                grp = h[top]
                if not isinstance(grp, h5py.Group):
                    continue

                # Top-level may be category like 'singleEQ' or have nested like
                # 'singleEQ/Ponly_ps10_below'. Splits live one or two levels in.
                def collect(g, depth=0):
                    if depth > 3:
                        return
                    for k in g.keys():
                        if k in ("train", "val", "test"):
                            splits_present.add(k)
                        elif isinstance(g[k], h5py.Group):
                            collect(g[k], depth + 1)

                collect(grp)
    split = _pick_split(splits_present)
    if not split:
        msg = f"no train/val/test split groups in {[str(f) for f in files]}"
        if kind == "eq":
            raise ValueError(msg)
        log.warning("%s; no noise records from this dataset", msg)
        return

    n = 0
    for h5p in files:
        csv_path = h5p.with_suffix("").as_posix() + "_metadata.csv"
        if not Path(csv_path).exists():
            log.warning("metadata CSV %s not found; skipping %s", csv_path, h5p)
            continue
        df = pd.read_csv(csv_path, low_memory=False)
        df = df[df["split"] == split]
        if rows:  # "start:stop" — one chunk of a large split, for parallel runs
            r0, r1 = (int(v) if v else None for v in rows.split(":"))
            df = df.iloc[r0:r1]
        if len(df) == 0:
            continue
        with h5py.File(h5p, "r") as h:
            for _, row in df.iterrows():
                if max_n and n >= max_n:
                    return
                out = _h5_yield_one(h, row, f"{root.name}_{h5p.stem}", filt=filt)
                if out is not None:
                    yield out
                    n += 1


def iter_h5_noise_pool(
    h5_root: Path, pool: str, max_noise: int = 0, filt: str = "bp145"
) -> Iterable[tuple[np.ndarray, dict]]:
    """Test split of a pooled-noise HDF5 (GeoNet / RockNet), full 90 s record."""
    root = Path(h5_root) / pool
    md = pd.read_csv(root / f"{pool}_dataset_90s_noise_metadata.csv", low_memory=False)
    md = md[md["split"] == "test"]
    with h5py.File(root / f"{pool}_dataset_90s_noise.h5", "r") as hf:
        for n, row in enumerate(md.itertuples(index=False)):
            if max_noise and n >= max_noise:
                break
            wf = hf[f"/{row.category}/test/waveforms"][int(row.hdf5_index)].T.astype(np.float32)
            yield (
                preprocess_array(wf, filt=filt),
                dict(
                    evid=f"{pool}_{int(row.hdf5_index)}",
                    label_type="noise",
                    labelP_sec=SENTINEL,
                    labelS_sec=SENTINEL,
                    polarity_label="",
                ),
            )
