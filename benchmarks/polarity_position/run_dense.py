#!/usr/bin/env python
"""Cache full unthresholded outputs for one dense polarity model.

The output HDF5 keeps all samplewise probabilities and a float32 cache of all
P and S local maxima separated by at least 0.5 s. The peak cache is independent
of a probability threshold, so later threshold sweeps do not rerun inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.signal import butter, find_peaks, sosfiltfilt
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # benchmarks/: rpm_bench
sys.path.insert(0, str(REPO))

import common
from rpm_bench import config

from redpan_motion.inference import REDPANPredictor

DEFAULT_RECORDS = HERE / "data" / "ceed_polarity_ud_38447.csv"
PEAK_DISTANCE = 50
LOGGER = logging.getLogger(__name__)
REDPAN_HIGHPASS_SOS = butter(
    4,
    1.0,
    btype="highpass",
    fs=common.SAMPLE_RATE,
    output="sos",
)


def load_redpan(model_name: str, device: str):
    checkpoint = "edge_rp90" if model_name == "edge_rp90" else "redpan_motion"
    predictor = REDPANPredictor.from_checkpoint(checkpoint, device=torch.device(device))
    model = predictor.model.eval()
    checkpoint_path = REPO / "redpan_motion" / "checkpoints" / checkpoint / "best.pt"
    return model, checkpoint_path


def redpan_batch(model, windows: np.ndarray, device: str):
    # Match the public deployment path. The phase and detector heads receive
    # demeaned, fourth-order, zero-phase 1 Hz high-pass waveforms followed by
    # per-channel z-score normalization. The polarity head receives the
    # unfiltered vertical component, scaled only by a positive value.
    centered = windows - windows.mean(axis=2, keepdims=True)
    filtered = sosfiltfilt(REDPAN_HIGHPASS_SOS, centered, axis=2).astype(np.float32)
    mean = filtered.mean(axis=2, keepdims=True)
    sd = filtered.std(axis=2, keepdims=True)
    normalized = (filtered - mean) / np.where(sd > 1e-8, sd, 1.0)
    z_raw = windows[:, 2:3, :].copy()
    z_max = np.max(np.abs(z_raw), axis=2, keepdims=True)
    z_raw /= np.where(z_max > 1e-9, z_max, 1.0)
    x = torch.from_numpy(normalized.astype(np.float32, copy=False)).to(device)
    z = torch.from_numpy(z_raw.astype(np.float32, copy=False)).to(device)
    with torch.inference_mode():
        output = model(x, z_raw=z)
    if len(output) == 4:
        phase, polarity, _, detector = output
    else:
        phase, polarity, detector = output
    return (
        phase.float().cpu().numpy(),
        polarity.float().cpu().numpy(),
        detector.float().cpu().numpy(),
        None,
    )


def compression_kwargs(name: str) -> dict:
    if name == "none":
        return {}
    out = {"compression": name, "shuffle": True}
    if name == "gzip":
        out["compression_opts"] = 1
    return out


def create_output(
    path: Path,
    records,
    model_name: str,
    length: int,
    positions: tuple[int, int, int],
    compression: str,
    records_hash: str,
    checkpoint_hash: str,
    source_hash: str | None,
) -> h5py.File:
    total = len(records) * 3
    max_peaks = (length + PEAK_DISTANCE - 1) // PEAK_DISTANCE + 2
    kw = compression_kwargs(compression)
    h5 = h5py.File(path, "w")
    h5.attrs["model"] = model_name
    h5.attrs["record_count"] = len(records)
    h5.attrs["flat_count"] = total
    h5.attrs["context_samples"] = length
    h5.attrs["positions_samples"] = positions
    h5.attrs["position_seconds"] = np.asarray(positions, dtype=float) / common.SAMPLE_RATE
    h5.attrs["records_sha256"] = records_hash
    h5.attrs["checkpoint_sha256"] = checkpoint_hash
    h5.attrs["peak_distance_samples"] = PEAK_DISTANCE
    h5.attrs["full_sequence_dtype"] = "float32"
    spec = common.EXTRA_DENSE.get(model_name)
    if spec is not None:
        for key, value in spec.attrs.items():
            h5.attrs[key] = value
    else:
        h5.attrs["phase_input_preprocessing"] = (
            "demean; fourth-order zero-phase 1 Hz Butterworth high-pass; per-channel z-score"
        )
        h5.attrs["polarity_input_preprocessing"] = (
            "unfiltered vertical component; max-absolute-value scaling"
        )
        h5.attrs["phase_channel_order"] = "P,S,noise"
        h5.attrs["phase_p_channel"] = 0
        h5.attrs["phase_s_channel"] = 1
    h5.attrs["polarity_channel_order"] = "none,up,down"
    if source_hash is not None:
        h5.attrs["model_source_commit"] = source_hash

    h5.create_dataset(
        "phase",
        shape=(total, 3, length),
        dtype="f4",
        chunks=(1, 3, length),
        **kw,
    )
    h5.create_dataset(
        "polarity",
        shape=(total, 3, length),
        dtype="f4",
        chunks=(1, 3, length),
        **kw,
    )
    if spec is not None and spec.event_length is not None:
        event_length = int(spec.event_length)
        h5.create_dataset(
            "event_center",
            shape=(total, 1, event_length),
            dtype="f4",
            chunks=(1, 1, event_length),
            **kw,
        )
    else:
        h5.create_dataset(
            "detector",
            shape=(total, 2, length),
            dtype="f4",
            chunks=(1, 2, length),
            **kw,
        )

    h5.create_dataset("catalog_phase", shape=(total, 2), dtype="f4")
    h5.create_dataset("catalog_polarity", shape=(total, 3), dtype="f4")
    h5.create_dataset("catalog_aux", shape=(total,), dtype="f4")
    for phase_name in ("p", "s"):
        h5.create_dataset(
            f"{phase_name}_peak_index",
            shape=(total, max_peaks),
            dtype="i2",
            fillvalue=-1,
            chunks=(min(128, total), max_peaks),
            **kw,
        )
        h5.create_dataset(
            f"{phase_name}_peak_score",
            shape=(total, max_peaks),
            dtype="f4",
            fillvalue=np.nan,
            chunks=(min(128, total), max_peaks),
            **kw,
        )
        h5.create_dataset(f"{phase_name}_peak_count", shape=(total,), dtype="i2")
    h5.create_dataset(
        "p_peak_polarity",
        shape=(total, max_peaks, 3),
        dtype="f4",
        fillvalue=np.nan,
        chunks=(min(32, total), max_peaks, 3),
        **kw,
    )
    h5.create_dataset(
        "p_peak_aux",
        shape=(total, max_peaks),
        dtype="f4",
        fillvalue=np.nan,
        chunks=(min(128, total), max_peaks),
        **kw,
    )

    position_index = np.tile(np.arange(3, dtype=np.int8), len(records))
    source_row = np.repeat(records.row.to_numpy(dtype=np.int64), 3)
    p_original = np.repeat(records.p_sample.to_numpy(dtype=np.int32), 3)
    s_original = np.repeat(records.s_sample.to_numpy(dtype=np.int32), 3)
    target_p = np.tile(np.asarray(positions, dtype=np.int32), len(records))
    target_s = target_p + s_original - p_original
    starts = p_original - target_p
    front = np.maximum(0, -starts).astype(np.int32)
    back = np.maximum(0, starts + length - 12000).astype(np.int32)
    h5.create_dataset("position_index", data=position_index)
    h5.create_dataset("source_row", data=source_row)
    h5.create_dataset("target_p", data=target_p)
    h5.create_dataset("target_s", data=target_s)
    h5.create_dataset("source_start", data=starts)
    h5.create_dataset("front_pad", data=front)
    h5.create_dataset("back_pad", data=back)
    h5.create_dataset("label", data=np.repeat(np.asarray(records.gt_polarity, dtype="S1"), 3))
    h5.create_dataset("completed", shape=(total,), dtype="?", fillvalue=False)
    return h5


def write_peak_cache(h5: h5py.File, lo: int, phase: np.ndarray, polarity: np.ndarray, aux):
    batch = len(phase)
    max_peaks = h5["p_peak_index"].shape[1]
    p_idx = np.full((batch, max_peaks), -1, dtype=np.int16)
    s_idx = np.full((batch, max_peaks), -1, dtype=np.int16)
    p_score = np.full((batch, max_peaks), np.nan, dtype=np.float32)
    s_score = np.full((batch, max_peaks), np.nan, dtype=np.float32)
    p_pol = np.full((batch, max_peaks, 3), np.nan, dtype=np.float32)
    p_aux = np.full((batch, max_peaks), np.nan, dtype=np.float32)
    p_count = np.zeros(batch, dtype=np.int16)
    s_count = np.zeros(batch, dtype=np.int16)
    p_channel = int(h5.attrs["phase_p_channel"])
    s_channel = int(h5.attrs["phase_s_channel"])
    for i in range(batch):
        pi, _ = find_peaks(phase[i, p_channel], distance=PEAK_DISTANCE)
        si, _ = find_peaks(phase[i, s_channel], distance=PEAK_DISTANCE)
        if len(pi) > max_peaks or len(si) > max_peaks:
            raise RuntimeError(f"peak cache too small: P={len(pi)}, S={len(si)}, max={max_peaks}")
        p_count[i], s_count[i] = len(pi), len(si)
        p_idx[i, : len(pi)] = pi.astype(np.int16)
        s_idx[i, : len(si)] = si.astype(np.int16)
        p_score[i, : len(pi)] = phase[i, p_channel, pi]
        s_score[i, : len(si)] = phase[i, s_channel, si]
        p_pol[i, : len(pi)] = np.take(polarity[i], pi, axis=1).T
        if aux is not None:
            if aux.shape[-1] == phase.shape[-1]:
                p_aux[i, : len(pi)] = aux[i, 0, pi]
            else:
                stride = -(-phase.shape[-1] // aux.shape[-1])  # samples per event value
                ai = np.minimum(pi // stride, aux.shape[-1] - 1)
                p_aux[i, : len(pi)] = aux[i, 0, ai]
    hi = lo + batch
    h5["p_peak_index"][lo:hi] = p_idx
    h5["p_peak_score"][lo:hi] = p_score
    h5["p_peak_count"][lo:hi] = p_count
    h5["s_peak_index"][lo:hi] = s_idx
    h5["s_peak_score"][lo:hi] = s_score
    h5["s_peak_count"][lo:hi] = s_count
    h5["p_peak_polarity"][lo:hi] = p_pol
    h5["p_peak_aux"][lo:hi] = p_aux


def write_batch(h5: h5py.File, lo: int, phase, polarity, detector, event):
    hi = lo + len(phase)
    target_p = h5["target_p"][lo:hi].astype(int)
    rows = np.arange(len(phase))
    h5["phase"][lo:hi] = phase
    h5["polarity"][lo:hi] = polarity
    if detector is not None:
        h5["detector"][lo:hi] = detector
        aux = detector
    else:
        h5["event_center"][lo:hi] = event
        aux = event
    p_channel = int(h5.attrs["phase_p_channel"])
    s_channel = int(h5.attrs["phase_s_channel"])
    h5["catalog_phase"][lo:hi, 0] = phase[rows, p_channel, target_p]
    h5["catalog_phase"][lo:hi, 1] = phase[rows, s_channel, h5["target_s"][lo:hi].astype(int)]
    h5["catalog_polarity"][lo:hi] = polarity[rows, :, target_p]
    if detector is not None:
        h5["catalog_aux"][lo:hi] = detector[rows, 0, target_p]
    else:
        stride = -(-phase.shape[-1] // event.shape[-1])  # samples per event value
        at_p = np.minimum(target_p // stride, event.shape[-1] - 1)
        h5["catalog_aux"][lo:hi] = event[rows, 0, at_p]
    write_peak_cache(h5, lo, phase, polarity, aux)
    h5["completed"][lo:hi] = True


def window_batches(records, handles, model_name, length, positions, batch_size, start_flat=0):
    windows: list[np.ndarray] = []
    indices: list[int] = []
    for i, row in records.iterrows():
        wf, p_sample, s_sample = common.read_waveform(handles, row)
        for j, target in enumerate(positions):
            flat = i * 3 + j
            if flat < start_flat:
                continue
            window, _, _, _, _, _ = common.shifted_window_3c(
                wf,
                p_sample,
                s_sample,
                target,
                length,
                str(row.trace_name),
                model_name,
                j,
            )
            windows.append(window)
            indices.append(flat)
            if len(windows) == batch_size:
                yield indices, np.stack(windows)
                windows.clear()
                indices.clear()
    if windows:
        yield indices, np.stack(windows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", required=True, choices=("edge_rp90", "redpan_motion", *common.EXTRA_DENSE)
    )
    p.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    config.add_config_arg(p)
    p.add_argument("--ceed-dir", type=Path, default=None, help="default: config key ceed_cache")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    p.add_argument("--resume", action="store_true")
    for spec in common.EXTRA_DENSE.values():
        if spec.add_arguments is not None:
            spec.add_arguments(p)
    args = p.parse_args()
    cfg = config.load(args.config)
    args.ceed_dir = args.ceed_dir or cfg["ceed_cache"]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    records = common.load_records(args.records, distinct=True, limit=args.limit)
    common.check_all_dense_placements(records)
    model_name = args.model
    length = common.DENSE_LENGTHS[model_name]
    positions = common.DENSE_POSITIONS[model_name]
    spec = common.EXTRA_DENSE.get(model_name)
    default_batch = {"edge_rp90": 48, "redpan_motion": 24}
    batch_size = args.batch_size or default_batch.get(model_name) or spec.batch_size
    source_commit = None
    if spec is not None:
        model, checkpoint_path, source_commit = spec.load(args, cfg, args.device)
    else:
        model, checkpoint_path = load_redpan(model_name, args.device)
    checkpoint_hash = common.sha256_file(checkpoint_path)
    records_hash = common.sha256_file(args.records)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_suffix(args.out.suffix + ".part")
    if part.exists() and not args.resume:
        raise SystemExit(f"partial output exists: {part}; pass --resume or move it")
    if part.exists():
        h5 = h5py.File(part, "r+")
        completed = h5["completed"][:]
        missing = np.flatnonzero(~completed)
        start_flat = int(missing[0]) if len(missing) else len(completed)
        if completed[start_flat:].any():
            raise RuntimeError("partial output is not a contiguous prefix")
        LOGGER.info("resuming at flat row %d / %d", start_flat, len(completed))
    else:
        h5 = create_output(
            part,
            records,
            model_name,
            length,
            positions,
            args.compression,
            records_hash,
            checkpoint_hash,
            source_commit,
        )
        start_flat = 0

    handles = common.open_ceed_files(records, args.ceed_dir)
    total = len(records) * 3
    t0 = time.time()
    try:
        iterator = window_batches(
            records, handles, model_name, length, positions, batch_size, start_flat=start_flat
        )
        progress = tqdm(total=total, initial=start_flat, desc=model_name, unit="window")
        for batch_no, (indices, windows) in enumerate(iterator):
            if indices != list(range(indices[0], indices[0] + len(indices))):
                raise RuntimeError("window rows are not contiguous")
            if spec is not None:
                outputs = spec.infer(model, windows, args.device)
            else:
                outputs = redpan_batch(model, windows, args.device)
            write_batch(h5, indices[0], *outputs)
            progress.update(len(indices))
            if batch_no % 20 == 0:
                h5.flush()
        progress.close()
        h5.attrs["elapsed_seconds_last_session"] = time.time() - t0
        h5.flush()
    finally:
        common.close_files(handles)
        h5.close()

    with h5py.File(part, "r") as check:
        if not check["completed"][:].all():
            raise RuntimeError("inference ended with incomplete rows")
    part.replace(args.out)
    manifest = {
        "model": model_name,
        "records": str(args.records.resolve()),
        "records_sha256": records_hash,
        "record_count": len(records),
        "positions_samples": list(positions),
        "context_samples": length,
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "model_source_commit": source_commit,
        "output": str(args.out.resolve()),
        "output_sha256": common.sha256_file(args.out),
        "elapsed_seconds_last_session": time.time() - t0,
        "device": args.device,
        "batch_size": batch_size,
        "compression": args.compression,
    }
    with open(args.out.with_suffix(".json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
