#!/usr/bin/env python
"""Sliding-window runs over whole records, the common protocol of Table II and Fig. 3.

Writes ``<results_root>/native/<model>/<dataset>.csv`` in the static-run schema (one row per
record; ``mask_peak`` = ``mask_mean`` = the record's detection peak, picks = the best peak inside
the tolerance window, or the highest peak of a noise record). Every model reads the same records,
demeaned, tapered (5% Tukey) and filtered over their full length, in windows of its own length that
slide with the scheme of its release (rpm_bench/native.py: the SeisBench baselines with the
``annotate`` arguments of their weights, a window end blinded where another window covers it and
the record ends kept; the RED-PAN models with the release predictor's 10 s step and Gaussian
position weights). ``--edges extend`` and ``--edges line`` taper instead only an extension of each
record end by 2.5% of its length, which is removed after the filter: the median of each component
("extend") or the level of the record end, from a straight line fitted to its first or last second
("line"). Both follow a record shorter than a window with the median of the filtered record
instead of zeros (``rpm_bench.static.EDGES``).

Models (``--model``):
  phasenet_stead phasenet_instance eqt_stead eqt_instance   SeisBench baselines, 1-45 Hz band pass
  edge rpm                                                 the 90 s models, 1 Hz high pass
  redpan redpan_240107                                     the 60 s RED-PAN, 1-45 Hz band pass
Datasets: stead geonet crew tw instance rose (Table II; earthquakes + the dataset's noise),
          stead_noise_test, geonet_noise_test, rocknet_noise_test (noise only; Fig. 3 pooled noise),
          rose_noise_test (noise only: the RoSE test noise windows, each cut to its middle 60 s as
          the RoSE benchmark reads them; Table II with ``score_table3.py --rose-noise test``),
          romplus (the 90 s ROMPLUS test windows, which the RoSE test traces replace in Table II),
          amber, amber_1khz (the test split of the AMBER downhole microseismic records at 2 kHz and
          decimated to 1 kHz, read as if sampled at 100 Hz, so all times in the rows are samples /
          100; AMBER column of Table II, scored by ``score_amber.py``).
RoSE: the released test split (``rose_root``), every earthquake trace with both a P and an S label,
whole (45-178 s). The noise windows of RoSE data version 3 and later are the dataset
rose_noise_test.
The first submission's PN-S / EQT-S STEAD and TW rows used the first 30,000 earthquakes in archive
order (``--max-eq 30000``); the revision runs every record. Picks and detections are searched
without the first and last ``--edge-sec`` (default 2 s) of each record, for every model; the rows
also keep the whole-record values (``*_prob_all``, ``mask_peak_all``) and ``record_sec``. The
SeisBench baselines read the channels in the order of their weights (Z, N, E); the first submission
passed them the records' E, N, Z order, which ``--legacy-channel-order`` reproduces.

GeoNet holdout noise records have tapered edges, which are replaced with spectrum-matched noise
(``restore_taper``); ``--seed`` (default 0) seeds that fill so a re-run is identical.
A record whose processing raises is logged and skipped, as in the manuscript run; the run exits
with an error if no record was read or every record failed.

Example:
    python run_native.py --model eqt_stead --dataset crew
    python run_native.py --model edge --dataset crew
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rpm_bench import config, datasets, models, static
from rpm_bench.constants import EDGE_SEC
from rpm_bench.native import load_model, process_trace

BASELINES = {
    "phasenet_stead": "phasenet:stead",
    "phasenet_instance": "phasenet:instance",
    "eqt_stead": "eqt:stead",
    "eqt_instance": "eqt:instance",
}
MODELS = tuple(BASELINES) + models.MODEL_KEYS
H5_DIRS = {"crew": "CREW", "tw": "TW", "instance": "INSTANCE", "romplus": "ROMPLUS"}
DATASETS = (
    ("stead", "geonet")
    + tuple(H5_DIRS)
    + ("rose", "stead_noise_test", "geonet_noise_test", "rocknet_noise_test", "rose_noise_test")
    + ("amber", "amber_1khz")
)


def source(ds: str, cfg) -> tuple[Path, str]:
    """(location, config key) a dataset is read from, for error messages."""
    if ds in H5_DIRS:
        return cfg["h5_root"] / H5_DIRS[ds], "h5_root"
    if ds in ("rose", "rose_noise_test"):
        return cfg["rose_root"], "rose_root"
    if ds in ("amber", "amber_1khz"):
        return cfg["amber_root"], "amber_root"
    if ds in ("geonet_noise_test", "rocknet_noise_test"):
        return cfg["h5_root"], "h5_root"
    key = {
        "stead": "stead_root",
        "geonet": "geonet_holdout_root",
        "stead_noise_test": "stead_noise_test_dir",
    }[ds]
    return cfg[key], key


def iterators(ds, cfg, max_eq, max_noise, filt="bp145", evids=None):
    """(earthquake iterator, noise iterator) of a dataset, preprocessed with ``filt``."""
    f = filt
    if ds == "stead":
        mc, mh = cfg["stead_root"] / "merge.csv", cfg["stead_root"] / "merge.hdf5"
        return (
            datasets.iter_stead_eq(mc, mh, max_eq, test_only=True, filt=f, evids=evids),
            datasets.iter_stead_noise(mc, mh, max_noise, test_only=True, filt=f),
        )
    if ds == "geonet":
        r = cfg["geonet_holdout_root"]
        return datasets.iter_geonet_eq(r, max_eq, filt=f), datasets.iter_geonet_noise(
            r, max_noise, filt=f
        )
    if ds in H5_DIRS:
        r = cfg["h5_root"] / H5_DIRS[ds]
        return (
            datasets.iter_h5_dataset(r, "eq", max_eq, filt=f),
            datasets.iter_h5_dataset(r, "noise", max_noise, filt=f),
        )
    if ds == "rose":
        return datasets.iter_rose_eq(cfg["rose_root"], max_eq, filt=f, evids=evids), iter(())
    if ds in ("amber", "amber_1khz"):
        r, down = cfg["amber_root"], 2 if ds == "amber_1khz" else 1
        return (
            datasets.iter_amber(r, "eq", max_eq, filt=f, down=down),
            datasets.iter_amber(r, "noise", max_noise, filt=f, down=down),
        )
    if ds == "rose_noise_test":  # the middle 60 s of each test noise window
        return iter(()), datasets.iter_rose_noise(cfg["rose_root"], max_noise, filt=f)
    if (
        ds == "stead_noise_test"
    ):  # the original 60 s trace, as the baselines read it from merge.hdf5
        return iter(()), datasets.iter_stead_noise_test(
            cfg["stead_noise_test_dir"], 3000, max_noise, filt=f
        )
    pool = {"geonet_noise_test": "GeoNet", "rocknet_noise_test": "RockNet"}[ds]
    return iter(()), datasets.iter_h5_noise_pool(cfg["h5_root"], pool, max_noise, filt=f)


def read_evids(path: Path) -> set[str]:
    """Record names from a .npy array or a text file with one name per line."""
    if path.suffix == ".npy":
        return {str(x) for x in np.load(path, allow_pickle=True).tolist()}
    with open(path) as fh:
        return {ln.strip() for ln in fh if ln.strip()}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--max-eq", type=int, default=0, help="cap on earthquake records (0 = all)")
    p.add_argument("--max-noise", type=int, default=0, help="cap on noise records (0 = all)")
    p.add_argument(
        "--filter",
        default=None,
        choices=["bp145", "hp1", "raw"],
        help="input filter (default: bp145 for the baselines and RED-PAN, hp1 for the 90 s models)",
    )
    p.add_argument(
        "--evids",
        type=Path,
        default=None,
        help="STEAD and RoSE: run only the earthquake records listed (.npy or text, one per line)",
    )
    p.add_argument(
        "--edge-sec",
        type=float,
        default=EDGE_SEC,
        help=f"seconds at each record end not searched for picks or detections (default {EDGE_SEC:g})",
    )
    p.add_argument(
        "--edges",
        default=static.EDGES,
        choices=static.EDGE_MODES,
        help="record ends before the filter: taper (a 5%% Tukey taper on the record, the runs of "
        "October 2026; default), extend (the median added at both ends and tapered there, "
        "removed after the filter) or line (the same with the level of each record end, from a "
        "straight line fitted to its first or last second, instead of the median); under extend "
        "and line a record shorter than a window is followed by its median",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of numpy's global RNG, which draws the GeoNet noise edge fill (default 0)",
    )
    p.add_argument(
        "--legacy-channel-order",
        action="store_true",
        help="baselines only: pass the records' E, N, Z order as in the first submission, instead "
        "of the Z, N, E order of the SeisBench weights",
    )
    p.add_argument(
        "--out", type=Path, default=None, help="default <results_root>/native/<model>/<dataset>.csv"
    )
    p.add_argument(
        "--device",
        default=models.default_device(),
        help="torch device (default: cuda:0 if available, else cpu)",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(args.seed)
    static.EDGES = args.edges
    cfg = config.load(args.config)
    order = None
    if args.model in BASELINES:
        model, model_name = load_model(BASELINES[args.model], args.device)
        filt = args.filter or "bp145"
        order = "ENZ" if args.legacy_channel_order else model.component_order
    else:
        if args.legacy_channel_order:
            p.error("--legacy-channel-order applies to the SeisBench baselines only")
        model, model_name = (
            models.load_model(args.model, cfg, args.device),
            models.LABEL[args.model],
        )
        filt = args.filter or models.FILTER[args.model]
    evids = read_evids(args.evids) if args.evids else None
    eq_it, nz_it = iterators(args.dataset, cfg, args.max_eq, args.max_noise, filt, evids)
    out = args.out or config.results_dir(cfg, "native", args.model) / f"{args.dataset}.csv"
    logging.info(
        "model=%s dataset=%s filter=%s edges=%s edge=%gs channels=%s -> %s",
        args.model,
        args.dataset,
        filt,
        static.EDGES,
        args.edge_sec,
        order or "ENZ",
        out,
    )
    rows, t0 = [], time.time()
    n_seen = n_fail = 0
    for wf, info in (x for it in (eq_it, nz_it) for x in it):
        n_seen += 1
        try:
            rows.append(
                process_trace(model_name, model, wf, info, args.device, args.edge_sec, order)
            )
        except Exception as e:
            # as in the manuscript run: a failing record is logged and skipped
            n_fail += 1
            if n_fail == 1:
                logging.exception(
                    "record %s failed (first failure; traceback follows)", info["evid"]
                )
            else:
                logging.error("record %s failed: %s", info["evid"], e)
        if n_seen % 500 == 0:
            logging.info("  %d records (%.1fs)", n_seen, time.time() - t0)
    if n_seen == 0:
        raise config.no_records_error(*source(args.dataset, cfg))
    if n_fail == n_seen:
        raise SystemExit(f"all {n_seen} records failed; see the first traceback above")
    if n_fail:
        logging.warning("%d of %d records failed and were skipped", n_fail, n_seen)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    logging.info("wrote %d rows -> %s (%.1fs)", len(rows), out, time.time() - t0)


if __name__ == "__main__":
    main()
