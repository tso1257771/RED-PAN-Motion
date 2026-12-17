#!/usr/bin/env python
"""Cache unthresholded Ross or DiTingMotion scores at three P positions.

By default the windows are placed on the catalog P. With ``--p-from-cache``, they are placed on the
P pick of a dense model instead (two-stage use: a picker supplies P, the classifier reads it): the
highest P candidate within 0.5 s of the catalog P in that model's cache at ``--p-position``, if its
probability is at least ``--p-threshold``. Records without such a pick are read at the catalog P and
flagged (``has_pick`` = 0), so the scorer can count them as failures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import signal
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # benchmarks/: rpm_bench

import common
import polbase_models as pm
from rpm_bench import config

DEFAULT_RECORDS = HERE / "data" / "ceed_polarity_ud_38447.csv"


def seeded_targets(model: str, targets=None) -> list[tuple[int, object]]:
    """(P sample in the window, seed part of the fill) for each window. Default: the three positions
    of ``common.SHORT_POSITIONS``. The same position always has the same seed."""
    saved = {t: j for j, t in enumerate(common.SHORT_POSITIONS[model])}
    return [(t, saved.get(t, f"sweep{t}")) for t in (saved if targets is None else targets)]


def ross_inputs(z: np.ndarray, p: int, trace_name: str, targets=None) -> np.ndarray:
    windows = seeded_targets("ross", targets)
    filtered = signal.sosfilt(
        pm.ross_filter_sos("hp1", pm.ROSS_FS),
        signal.detrend(np.asarray(z, dtype=np.float64), type="linear"),
    )
    out = np.empty((len(windows), pm.ROSS_NPTS, 1), dtype=np.float32)
    for j, (target, key) in enumerate(windows):
        win, _, _, _ = common.shifted_window_1d(
            filtered,
            p,
            target,
            pm.ROSS_NPTS,
            (trace_name, "ross", key, 2),
        )
        out[j, :, 0] = pm.peak_normalise(win)
    return out


def ditingmotion_inputs(z: np.ndarray, p: int, trace_name: str, targets=None) -> np.ndarray:
    from obspy import Trace

    windows = seeded_targets("ditingmotion", targets)
    tr = Trace(np.asarray(z, dtype=np.float64))
    tr.stats.sampling_rate = 100.0
    tr.detrend("demean")
    try:
        tr.detrend(type="linear")
    except (TypeError, ValueError):
        tr.detrend(type="constant")
    tr.taper(0.001)
    out = np.zeros((len(windows), pm.DT_NPTS, 2), dtype=np.float32)
    for j, (target, key) in enumerate(windows):
        win, _, _, _ = common.shifted_window_1d(
            tr.data,
            p,
            target,
            pm.DT_NPTS,
            (trace_name, "ditingmotion", key, 2),
        )
        x = win.astype(np.float64)
        x -= np.mean(x)
        sd = float(np.std(x))
        if sd > 0:
            x /= sd
        out[j, :, 0] = x.astype(np.float32)
        # This feature remains anchored at the model's expected centre. Moving
        # it to the catalog P would disclose the label to the classifier.
        out[j, pm.DT_HALF + 1 :, 1] = np.sign(np.diff(x[pm.DT_HALF :]))
    return out


def model_p_picks(cache: Path, records, position: int, threshold: float):
    """(P sample in record coordinates, has pick) per record of ``records`` from a dense-model
    cache: the scorer's label-matched candidate (``score.best_label_matched_peak``, 0.5 s)."""
    import score

    with h5py.File(cache, "r") as h5:
        take = np.flatnonzero(h5["position_index"][:] == position)
        rows = h5["source_row"][:][take]
        start = h5["source_start"][:][take].astype(np.int64)
        index = h5["p_peak_index"][:][take].astype(np.float64)
        best, selected = score.best_label_matched_peak(
            index, h5["p_peak_score"][:][take], h5["p_peak_count"][:][take].astype(int),
            h5["target_p"][:][take].astype(int), tolerance=50, companion=index[..., None],
        )  # fmt: skip
    has = np.isfinite(best) & (best >= threshold)
    sample = np.where(has, start + np.nan_to_num(selected[:, 0]).astype(np.int64), -1)
    by_row = dict(zip(rows.tolist(), zip(sample.tolist(), has.tolist())))
    missing = set(records.row) - set(by_row)
    if missing:
        raise ValueError(f"{cache}: {len(missing)} records have no row at position {position}")
    return (np.array([by_row[r][0] for r in records.row]),
            np.array([by_row[r][1] for r in records.row]))  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=("ross", "ditingmotion"))
    p.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    p.add_argument(
        "--config",
        default=None,
        help="harness YAML config for the default locations (needs PyYAML; or pass every path)",
    )
    p.add_argument("--ceed-dir", type=Path, default=None, help="default: config key ceed_cache")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--p-from-cache",
        type=Path,
        default=None,
        help="dense-model cache whose P picks place the windows (default: the catalog P)",
    )
    p.add_argument("--p-position", type=int, default=1, help="position index of that cache")
    p.add_argument("--p-threshold", type=float, default=0.3, help="P probability of a pick")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--ross-json", type=Path, default=None, help="default: config key ross_json")
    p.add_argument("--ross-h5", type=Path, default=None, help="default: config key ross_h5")
    p.add_argument(
        "--ditingmotion-h5",
        type=Path,
        default=None,
        help="default: config key ditingmotion_h5",
    )
    args = p.parse_args()
    if None in (args.ceed_dir, args.ross_json, args.ross_h5, args.ditingmotion_h5):
        cfg = config.load(args.config)
        args.ceed_dir = args.ceed_dir or cfg["ceed_cache"]
        args.ross_json = args.ross_json or cfg["ross_json"]
        args.ross_h5 = args.ross_h5 or cfg["ross_h5"]
        args.ditingmotion_h5 = args.ditingmotion_h5 or cfg["ditingmotion_h5"]

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    records = common.load_records(args.records, distinct=True, limit=args.limit)
    positions = common.SHORT_POSITIONS[args.model]
    length = common.SHORT_LENGTHS[args.model]
    n = len(records)
    if args.model == "ross":
        model = pm.build_ross(str(args.ross_json), str(args.ross_h5))
        inputs = np.empty((n * 3, length, 1), dtype=np.float32)
        model_files = [args.ross_json, args.ross_h5]
    else:
        model = pm.load_ditingmotion(str(args.ditingmotion_h5))
        inputs = np.empty((n * 3, length, 2), dtype=np.float32)
        model_files = [args.ditingmotion_h5]

    if args.p_from_cache is not None:
        p_pick, has_pick = model_p_picks(
            args.p_from_cache, records, args.p_position, args.p_threshold
        )
        print(f"P picks from {args.p_from_cache}: {has_pick.sum()} of {n} records")
    handles = common.open_ceed_files(records, args.ceed_dir)
    t0 = time.time()
    try:
        for i, row in tqdm(records.iterrows(), total=n, desc=f"read {args.model}"):
            wf, p_sample, _ = common.read_waveform(handles, row)
            if args.p_from_cache is not None and has_pick[i]:
                p_sample = int(p_pick[i])
            batch = (
                ross_inputs(wf[2], p_sample, str(row.trace_name))
                if args.model == "ross"
                else ditingmotion_inputs(wf[2], p_sample, str(row.trace_name))
            )
            inputs[i * 3 : i * 3 + 3] = batch
    finally:
        common.close_files(handles)

    predicted = model.predict(inputs, batch_size=args.batch_size, verbose=1)
    if args.model == "ross":
        scores = np.asarray(predicted, dtype=np.float32).reshape(n, 3, 3)
        clarity = None
    else:
        polarity, clarity_flat = pm.ditingmotion_outputs(predicted)
        scores = np.asarray(polarity, dtype=np.float32).reshape(n, 3, 3)
        clarity = np.asarray(clarity_flat, dtype=np.float32).reshape(n, 3, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_suffix(args.out.suffix + ".part")
    if part.exists():
        part.unlink()
    with h5py.File(part, "w") as h5:
        h5.attrs["model"] = args.model
        h5.attrs["record_count"] = n
        h5.attrs["positions_samples"] = positions
        h5.attrs["position_seconds"] = np.asarray(positions, dtype=float) / common.SAMPLE_RATE
        h5.attrs["class_order"] = "up,down,unknown"
        h5.attrs["records_sha256"] = common.sha256_file(args.records)
        h5.attrs["elapsed_seconds"] = time.time() - t0
        h5.create_dataset("scores", data=scores, dtype="f4")
        if clarity is not None:
            h5.attrs["clarity_order"] = "impulsive,emergent,unknown"
            h5.create_dataset("clarity", data=clarity, dtype="f4")
        h5.create_dataset("source_row", data=records.row.to_numpy(dtype=np.int64))
        h5.create_dataset("p_sample", data=records.p_sample.to_numpy(dtype=np.int32))
        h5.attrs["p_source"] = "catalog" if args.p_from_cache is None else str(args.p_from_cache)
        if args.p_from_cache is not None:
            h5.attrs["p_position"] = args.p_position
            h5.attrs["p_threshold"] = args.p_threshold
            h5.create_dataset("p_used", data=np.where(has_pick, p_pick, records.p_sample))
            h5.create_dataset("has_pick", data=has_pick.astype(np.int8))
        h5.create_dataset("s_sample", data=records.s_sample.to_numpy(dtype=np.int32))
        h5.create_dataset(
            "label",
            data=np.asarray(records.gt_polarity, dtype="S1"),
        )
    part.replace(args.out)

    manifest = {
        "model": args.model,
        "records": str(args.records.resolve()),
        "records_sha256": common.sha256_file(args.records),
        "record_count": n,
        "positions_samples": list(positions),
        "p_source": "catalog" if args.p_from_cache is None else str(args.p_from_cache),
        "position_seconds": [v / common.SAMPLE_RATE for v in positions],
        "checkpoint_sha256": {str(path): common.sha256_file(path) for path in model_files},
        "output": str(args.out.resolve()),
        "output_sha256": common.sha256_file(args.out),
        "elapsed_seconds": time.time() - t0,
    }
    with open(args.out.with_suffix(".json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
