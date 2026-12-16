"""Shared data and window helpers for the CEED polarity-position benchmark."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))  # benchmarks/: rpm_bench
from rpm_bench import extra

DT = 0.01
SAMPLE_RATE = 100
N_POSITIONS = 3

DENSE_POSITIONS = {
    "edge_rp90": (1125, 2250, 3375),
    "redpan_motion": (1125, 2250, 3375),
}
DENSE_LENGTHS = {
    "edge_rp90": 9000,
    "redpan_motion": 9000,
}
# dense models run by programs outside this repository (rpm_bench.extra)
EXTRA_DENSE = extra.dense_polarity()
for _name, _spec in EXTRA_DENSE.items():
    DENSE_POSITIONS[_name] = tuple(_spec.positions)
    DENSE_LENGTHS[_name] = int(_spec.length)
SHORT_POSITIONS = {
    # Ross was trained with a uniform shift of at most 0.5 s around the
    # centre of its 4 s proposal window.
    "ross": (150, 200, 250),
    "ditingmotion": (32, 64, 96),
}
SHORT_LENGTHS = {"ross": 400, "ditingmotion": 128}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_records(path: str | Path, distinct: bool = True, limit: int = 0) -> pd.DataFrame:
    """Read the CEED test list (score_table5.py) in stable order and optionally remove repeats."""
    out = pd.read_csv(path)
    required = {
        "row",
        "trace_name",
        "region",
        "year",
        "p_sample",
        "s_sample",
        "gt_polarity",
        "duplicate_of_earlier_row",
    }
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"record list is missing columns: {sorted(missing)}")
    if distinct:
        out = out[~out["duplicate_of_earlier_row"].astype(bool)]
    out = out.reset_index(drop=True)
    if limit > 0:
        out = out.iloc[:limit].copy()
    if not out["gt_polarity"].isin(("U", "D")).all():
        raise ValueError("the benchmark list must contain only U and D labels")
    return out


def open_ceed_files(
    records: pd.DataFrame, ceed_dir: str | Path
) -> dict[tuple[str, int], h5py.File]:
    """Open the six CEED year files used by a record list."""
    ceed_dir = Path(ceed_dir)
    pairs = sorted({(str(r), int(y)) for r, y in zip(records.region, records.year)})
    out: dict[tuple[str, int], h5py.File] = {}
    for region, year in pairs:
        path = ceed_dir / f"waveforms{region}{year}.hdf5"
        if not path.is_file():
            raise FileNotFoundError(path)
        out[(region, year)] = h5py.File(path, "r")
    return out


def close_files(handles: dict[tuple[str, int], h5py.File]) -> None:
    for handle in handles.values():
        handle.close()


def read_waveform(
    handles: dict[tuple[str, int], h5py.File], row: pd.Series
) -> tuple[np.ndarray, int, int]:
    """Read one ENZ CEED record and verify its phase indices."""
    ds = handles[(str(row.region), int(row.year))]["data"][str(row.trace_name)]
    waveform = ds[()].astype(np.float32, copy=False)
    if waveform.shape != (3, 12000):
        raise ValueError(f"{row.trace_name}: expected (3, 12000), got {waveform.shape}")
    p_h5 = int(ds.attrs["p_phase_index"])
    s_h5 = int(ds.attrs["s_phase_index"])
    if p_h5 != int(row.p_sample) or s_h5 != int(row.s_sample):
        raise ValueError(
            f"{row.trace_name}: list P/S {(row.p_sample, row.s_sample)} != HDF5 {(p_h5, s_h5)}"
        )
    return waveform, p_h5, s_h5


def _seed(*parts: object) -> int:
    """Stable 64 bit seed. Python's randomized hash is not used."""
    text = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little", signed=False)


def matching_noise(reference: np.ndarray, output_length: int, seed: int) -> np.ndarray:
    """Generate deterministic noise with the reference mean, SD, and spectrum.

    This is the project ``generate_matching_noise`` rule with a local random
    generator so a benchmark record can be reproduced independently of batch
    order.
    """
    if output_length <= 0:
        return np.empty(0, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.zeros(output_length, dtype=np.float32)
    rng = np.random.default_rng(seed)
    mean = float(np.mean(ref))
    sd = float(np.std(ref))
    if ref.size < 50:
        return rng.normal(mean, max(sd, 1e-6), output_length).astype(np.float32)

    ref_amplitude = np.abs(np.fft.rfft(ref))
    white = rng.normal(0.0, 1.0, output_length)
    white_fft = np.fft.rfft(white)
    ref_freqs = np.linspace(0.0, 1.0, ref_amplitude.size)
    out_freqs = np.linspace(0.0, 1.0, white_fft.size)
    amplitude = np.interp(out_freqs, ref_freqs, ref_amplitude)
    shaped_fft = white_fft * amplitude / (np.abs(white_fft) + 1e-10)
    out = np.fft.irfft(shaped_fft, n=output_length)
    out -= np.mean(out)
    out_sd = float(np.std(out))
    if out_sd > 1e-10:
        out *= sd / out_sd
    out += mean
    return out.astype(np.float32)


def shifted_window_1d(
    trace: np.ndarray,
    p_sample: int,
    target_p: int,
    length: int,
    seed_parts: tuple[object, ...],
) -> tuple[np.ndarray, int, int, int]:
    """Place P at ``target_p`` and fill missing samples with pre-P noise."""
    x = np.asarray(trace)
    start = int(p_sample) - int(target_p)
    end = start + int(length)
    src_lo = max(0, start)
    src_hi = min(x.size, end)
    dst_lo = src_lo - start
    dst_hi = dst_lo + max(0, src_hi - src_lo)
    front = dst_lo
    back = length - dst_hi
    dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.dtype(np.float32)
    out = np.empty(length, dtype=dtype)
    if src_hi > src_lo:
        out[dst_lo:dst_hi] = x[src_lo:src_hi]
    reference = x[: max(0, int(p_sample))]
    if front:
        out[:front] = matching_noise(reference, front, _seed(*seed_parts, "front"))
    if back:
        out[dst_hi:] = matching_noise(reference, back, _seed(*seed_parts, "back"))
    return out, start, front, back


def shifted_window_3c(
    waveform: np.ndarray,
    p_sample: int,
    s_sample: int,
    target_p: int,
    length: int,
    trace_name: str,
    model: str,
    position_index: int,
) -> tuple[np.ndarray, int, int, int, int, int]:
    """Build one shifted physical context with P and S retained in the window."""
    wf = np.asarray(waveform, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[0] != 3:
        raise ValueError(f"expected waveform (3, T), got {wf.shape}")
    start = int(p_sample) - int(target_p)
    end = start + int(length)
    src_lo = max(0, start)
    src_hi = min(wf.shape[1], end)
    dst_lo = src_lo - start
    dst_hi = dst_lo + max(0, src_hi - src_lo)
    front = dst_lo
    back = length - dst_hi
    out = np.empty((3, length), dtype=np.float32)
    if src_hi > src_lo:
        out[:, dst_lo:dst_hi] = wf[:, src_lo:src_hi]
    for channel in range(3):
        reference = wf[channel, : max(0, int(p_sample))]
        base = (trace_name, model, position_index, channel)
        if front:
            out[channel, :front] = matching_noise(reference, front, _seed(*base, "front"))
        if back:
            out[channel, dst_hi:] = matching_noise(reference, back, _seed(*base, "back"))

    new_p = int(target_p)
    new_s = new_p + int(s_sample) - int(p_sample)
    if not (0 <= new_p < length and 0 <= new_s < length):
        raise ValueError(f"{trace_name}: shifted phases outside {length}: P={new_p}, S={new_s}")
    return out, new_p, new_s, start, front, back


def check_all_dense_placements(records: pd.DataFrame) -> None:
    """Fail before inference if any labeled P or S would leave a model context."""
    sp = records.s_sample.to_numpy(dtype=int) - records.p_sample.to_numpy(dtype=int)
    for model, positions in DENSE_POSITIONS.items():
        length = DENSE_LENGTHS[model]
        for target in positions:
            new_s = target + sp
            if np.any(new_s < 0) or np.any(new_s >= length):
                bad = np.flatnonzero((new_s < 0) | (new_s >= length))[:5]
                raise ValueError(f"{model} target {target}: S outside context at rows {bad}")
