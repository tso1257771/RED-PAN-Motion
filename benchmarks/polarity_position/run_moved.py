#!/usr/bin/env python
"""Table III: polarity of one model when the P arrival moves inside its input window (0 to 0.5 s).

The window is cut so that the catalog P lies 0 to 0.5 s before or after the reference position of
the model, in steps of 0.1 s: the middle position of ``common.DENSE_POSITIONS`` for a model with an
output at every sample, and the window center for Ross et al. and DiTingMotion. The windows, the fill
of the record ends and the preprocessing are those of ``run_dense.py`` and ``run_short.py``.

A model with a picker finds P by itself in every window: the highest P peak within 0.5 s of the
catalog P. Its probability, its offset from the catalog P and the polarity at that sample are saved.
Ross et al. and DiTingMotion have no picker, so only their polarity is saved. No threshold is applied
here. ``score_moved.py`` applies the thresholds and prints the table.

    python run_moved.py --config ../config.yaml --model edge_rp90 --out outputs/edge_rp90_moved.npz
    # in the TensorFlow environment of run_short.py
    python run_moved.py --config ../config.yaml --model ross --out outputs/ross_moved.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # benchmarks/: rpm_bench

import common
from rpm_bench import config

STEPS = tuple(range(-50, 51, 10))  # samples; positive: the catalog P after the reference position
P_TOLERANCE = 50  # samples
SHORT = tuple(common.SHORT_POSITIONS)
DENSE = tuple(common.DENSE_POSITIONS)


def own_pick(p_probability: np.ndarray, target: int, distance: int) -> int | None:
    """Sample of the highest P peak within ``P_TOLERANCE`` of ``target``, or None."""
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(p_probability, distance=distance)
    peaks = peaks[np.abs(peaks - target) <= P_TOLERANCE]
    return int(peaks[np.argmax(p_probability[peaks])]) if len(peaks) else None


def run_dense_model(args, cfg, records) -> dict:
    """P probability and offset of the model's own pick, and the polarity there, (records, steps)."""
    import run_dense
    import torch

    # Full single precision. The reduced precision that some GPUs use for convolutions (TF32) changes
    # an output by about 1e-3 with the batch size alone.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    name, spec = args.model, common.EXTRA_DENSE.get(args.model)
    length, reference = common.DENSE_LENGTHS[name], common.DENSE_POSITIONS[name][1]
    if spec is not None:
        model, weights, _ = spec.load(args, cfg, device)
        p_channel = int(spec.attrs["phase_p_channel"])
    else:
        model, weights = run_dense.load_redpan(name, device)
        p_channel = 0
    n, k = len(records), len(STEPS)
    p_score = np.zeros((n, k), np.float32)
    p_offset = np.zeros((n, k), np.int16)
    up, down = np.full((n, k), np.nan, np.float32), np.full((n, k), np.nan, np.float32)
    windows, places = [], []

    def flush():
        batch = np.stack(windows)
        out = (
            spec.infer(model, batch, device)
            if spec
            else run_dense.redpan_batch(model, batch, device)
        )
        for b, (i, j, target) in enumerate(places):
            pick = own_pick(out[0][b, p_channel], target, run_dense.PEAK_DISTANCE)
            if pick is not None:
                p_score[i, j], p_offset[i, j] = out[0][b, p_channel, pick], pick - target
                up[i, j], down[i, j] = out[1][b, 1, pick], out[1][b, 2, pick]
        windows.clear()
        places.clear()

    handles = common.open_ceed_files(records, args.ceed_dir)
    t0 = time.time()
    try:
        for i, (_, row) in enumerate(records.iterrows()):
            wf, p, s = common.read_waveform(handles, row)
            for j, step in enumerate(STEPS):
                target = reference + step
                # the window that is not moved has the fill of the middle position of run_dense.py
                key = 1 if step == 0 else f"sweep{target}"
                w = common.shifted_window_3c(
                    wf, p, s, target, length, str(row.trace_name), name, key
                )
                windows.append(w[0])
                places.append((i, j, target))
                if len(windows) == args.batch_size:
                    flush()
            if i % 2000 == 0:
                print(f"{name}: record {i} of {n}, {time.time() - t0:.0f} s", flush=True)
        if windows:
            flush()
    finally:
        common.close_files(handles)
    return dict(up=up, down=down, p_score=p_score, p_offset=p_offset,
                weights_sha256=common.sha256_file(weights))  # fmt: skip


def run_short_model(args, records) -> dict:
    """Up and down outputs of a first-motion classifier, (records, steps)."""
    import polbase_models as pm
    import run_short

    name = args.model
    targets = [common.SHORT_LENGTHS[name] // 2 + step for step in STEPS]
    inputs = run_short.ross_inputs if name == "ross" else run_short.ditingmotion_inputs
    handles = common.open_ceed_files(records, args.ceed_dir)
    x = []
    try:
        for _, row in records.iterrows():
            wf, p, _ = common.read_waveform(handles, row)
            x.append(inputs(wf[2], p, str(row.trace_name), targets))
    finally:
        common.close_files(handles)
    x = np.concatenate(x)
    if name == "ross":
        out = pm.build_ross(str(args.ross_json), str(args.ross_h5)).predict(
            x, batch_size=args.batch_size, verbose=2
        )
        weights = args.ross_h5
    else:
        out, _ = pm.ditingmotion_outputs(
            pm.load_ditingmotion(str(args.ditingmotion_h5)).predict(
                x, batch_size=args.batch_size, verbose=2
            )
        )
        weights = args.ditingmotion_h5
    out = np.asarray(out, dtype=np.float32).reshape(
        len(records), len(STEPS), 3
    )  # up, down, unknown
    return dict(up=out[..., 0], down=out[..., 1], weights_sha256=common.sha256_file(weights))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, choices=(*DENSE, *SHORT))
    p.add_argument("--records", type=Path, default=HERE / "data" / "ceed_polarity_ud_38447.csv")
    p.add_argument(
        "--config",
        default=None,
        help="harness YAML config for the default locations (needs PyYAML; or pass every path)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="first records only, for a short test")
    p.add_argument("--batch-size", type=int, default=0, help="default: 48, or 1024 for classifiers")
    p.add_argument("--device", default=None, help="default: cuda when available")
    for key in ("ceed-dir", "ross-json", "ross-h5", "ditingmotion-h5"):
        p.add_argument(f"--{key}", type=Path, default=None, help="default: the harness config")
    for spec in common.EXTRA_DENSE.values():
        if spec.add_arguments is not None:
            spec.add_arguments(p)
    args = p.parse_args()
    short = args.model in SHORT
    args.batch_size = args.batch_size or (1024 if short else 48)
    needed = {"ceed_dir": "ceed_cache"}
    if short:
        keys = ("ross_json", "ross_h5") if args.model == "ross" else ("ditingmotion_h5",)
        needed.update({k: k for k in keys})
    missing = [k for k in needed if getattr(args, k) is None]
    cfg = config.load(args.config) if missing or not short else None
    for k in missing:
        setattr(args, k, cfg[needed[k]])

    records = common.load_records(args.records, distinct=True, limit=args.limit)
    out = run_short_model(args, records) if short else run_dense_model(args, cfg, records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        model=args.model,
        position_s=np.asarray(STEPS) / common.SAMPLE_RATE,
        source_row=records.row.to_numpy(dtype=np.int64),
        label=records.gt_polarity.to_numpy(dtype="U1"),
        records_sha256=common.sha256_file(args.records),
        **out,
    )
    print(f"{args.model}: {len(records)} records at {len(STEPS)} positions written to {args.out}")


if __name__ == "__main__":
    main()
