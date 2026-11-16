#!/usr/bin/env python
"""Verify the benchmark batch path against the public RED-PAN inference API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # benchmarks/: rpm_bench
sys.path.insert(0, str(REPO))

import common
import run_dense
from rpm_bench import config

from redpan_motion.inference import REDPANPredictor
from redpan_motion.signal import highpass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("edge_rp90", "redpan_motion"), default="edge_rp90")
    parser.add_argument("--records", type=Path, default=run_dense.DEFAULT_RECORDS)
    config.add_config_arg(parser)
    parser.add_argument(
        "--ceed-dir", type=Path, default=None, help="default: config key ceed_cache"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.ceed_dir = args.ceed_dir or config.load(args.config)["ceed_cache"]

    records = common.load_records(args.records, distinct=True, limit=1)
    handles = common.open_ceed_files(records, args.ceed_dir)
    try:
        row = records.iloc[0]
        waveform, p_sample, s_sample = common.read_waveform(handles, row)
        target = common.DENSE_POSITIONS[args.model][1]
        length = common.DENSE_LENGTHS[args.model]
        window, *_ = common.shifted_window_3c(
            waveform,
            p_sample,
            s_sample,
            target,
            length,
            str(row.trace_name),
            args.model,
            1,
        )
    finally:
        common.close_files(handles)

    checkpoint = "edge_rp90" if args.model == "edge_rp90" else "redpan_motion"
    predictor = REDPANPredictor.from_checkpoint(checkpoint, device=torch.device(args.device))
    batch_phase, batch_polarity, batch_detector, _ = run_dense.redpan_batch(
        predictor.model,
        window[None],
        args.device,
    )
    api_phase, api_detector, api_polarity = predictor.predict_arrays(
        highpass(window, 1.0),
        mode="single",
        z_raw=window[2],
    )

    differences = {
        "phase": float(np.max(np.abs(batch_phase[0].T - api_phase))),
        "detector": float(np.max(np.abs(batch_detector[0].T - api_detector))),
        "polarity": float(np.max(np.abs(batch_polarity[0].T - api_polarity))),
    }
    print(differences)
    if max(differences.values()) > 2e-6:
        raise SystemExit("benchmark preprocessing does not match the public inference API")


if __name__ == "__main__":
    main()
