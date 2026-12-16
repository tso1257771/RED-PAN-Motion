"""Paths of the run outputs the scorers read (all under ``results_root``):

static/<model>/<dataset>.csv                  run_static.py
static/<model>/<dataset>_picks.csv            run_static.py --picks (pick F1, --protocol static)
noise/<model>/noisefp[_triggers]_<POOL>.csv   run_noise.py
native/<model>/<dataset>.csv                  run_native.py
polarity/<model>_polarity_per_event.csv       run_polarity.py
streaming/<model>/{eq,noise}/*.csv            run_streaming.py
"""

from __future__ import annotations

import json
from pathlib import Path

POOLS = ("STEAD_test", "GeoNet_test", "INSTANCE_test", "RockNet_test", "TW_test")  # 92,213 records
# static test (score_table2.py); GeoNet = the 2013-2014 holdout (70,583 earthquakes), as in the manuscript
TABLE2_SETS = ("ceed_nc", "ceed_sc", "crew", "geonet", "instance", "romplus", "stead_h5", "tw")
HELDOUT_SETS = (
    "ceed_nc",
    "ceed_sc",
    "crew",
    "geonet",
    "instance",
    "romplus",
    "stead_h5",
    "tw",
)  # score_table4.py, score_duration.py
SHARED_SETS = ("stead", "geonet", "crew", "tw", "instance", "rose")  # Table II, Fig. 3
# the first submission's Table III and Fig. 3 (``--protocol static``): the 90 s ROMPLUS test windows
# in place of the RoSE test traces
STATIC_SHARED_SETS = SHARED_SETS[:-1] + ("romplus",)
NAME = {
    "ceed_nc": "CEED-NC",
    "ceed_sc": "CEED-SC",
    "crew": "CREW",
    "geonet": "GeoNet",
    "geonet_val": "GeoNet",
    "instance": "INSTANCE",
    "romplus": "ROMPLUS",
    "rose": "RoSE",
    "stead": "STEAD",
    "stead_h5": "STEAD",
    "tw": "TW",
}


def shared_sets(protocol: str = "native") -> tuple[str, ...]:
    """The six datasets of Table II and Fig. 3 under ``protocol`` (native or static)."""
    return STATIC_SHARED_SETS if protocol == "static" else SHARED_SETS


def static_csv(cfg: dict, model: str, dataset: str) -> Path:
    return cfg["results_root"] / "static" / model / f"{dataset}.csv"


def noise_csv(cfg: dict, model: str, pool: str, triggers: bool = True) -> Path:
    return (
        cfg["results_root"]
        / "noise"
        / model
        / f"noisefp_{'triggers_' if triggers else ''}{pool}.csv"
    )


def picks_csv(cfg: dict, model: str, dataset: str) -> Path:
    """Per-record scored picks of a RED-PAN static run (``run_static.py --picks``)."""
    return cfg["results_root"] / "static" / model / f"{dataset}_picks.csv"


def native_csv(cfg: dict, model: str, dataset: str) -> Path:
    return cfg["results_root"] / "native" / model / f"{dataset}.csv"


def polarity_csv(cfg: dict, model: str) -> Path:
    return cfg["results_root"] / "polarity" / f"{model}_polarity_per_event.csv"


def stead_heldout(cfg: dict):
    """(clean_eq, test_noise): STEAD test.npy earthquakes that are not in the 90 s training or
    validation split (16,301), and the test.npy noise names (23,526)."""
    import numpy as np
    import pandas as pd

    md = pd.read_csv(
        cfg["h5_root"] / "STEAD" / "STEAD_dataset_90s_singleEQ_metadata.csv",
        usecols=["sample_id", "split"],
        low_memory=False,
    )
    core = lambda s: (str(s).removeprefix("singleEQ_")).removesuffix("_EV")
    seen = set(md.assign(c=md.sample_id.map(core)).query("split in ['train','val']").c)
    # test.npy of the STEAD release is an object array of trace names, so it needs
    # allow_pickle; check its md5 (README, Data) before loading a copy from elsewhere.
    t = np.load(cfg["stead_root"] / "test.npy", allow_pickle=True)
    clean = {str(x) for x in t if str(x).endswith("_EV") and str(x)[:-3] not in seen}
    noise = {str(x) for x in t if not str(x).endswith("_EV")}
    return clean, noise


def rose_manual_evids(cfg: dict) -> set[str]:
    """The RoSE test records (both labels) whose P and S labels are both analyst picks
    (``trace_p_status`` and ``trace_s_status`` "manual"; 9,611 of 27,309). The other labels were set
    by the RED-PAN 60 s release of 2024, so a RED-PAN model is partly scored against its own picks
    on the full set (``score_table3.py --rose-labels manual``)."""
    from .datasets import rose_records

    df = rose_records(cfg["rose_root"])
    return set(df.evid[(df.trace_p_status == "manual") & (df.trace_s_status == "manual")])


EXCLUDE_LIST_GLOB = "*_test_exclude.csv"


def exclusion_files(paths) -> list[Path]:
    """The exclusion lists named by ``paths``: files as given, a directory for its
    ``*_test_exclude.csv`` files (sorted); a missing path or an empty directory is an error."""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(p.glob(EXCLUDE_LIST_GLOB))
            if not found:
                raise FileNotFoundError(f"no {EXCLUDE_LIST_GLOB} in {p}")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def read_exclusions(paths, via_ceed_sc_mosaic: str = "drop") -> dict[str, set[str]]:
    """{dataset: names of the records to drop} from the exclusion lists ``paths``
    (``exclusion_files``).

    A list is a CSV with the columns ``evid, label_type, native_csv, reason,
    via_ceed_sc_mosaic_only``, where ``native_csv`` names the dataset (the benchmark PC's
    ``<dataset>_test_exclude.csv``: every test record whose event is in the training or validation
    data of the 90 s models; ``<dataset>_test_shared_recordings.csv``: only the records whose own
    recording is), or with ``row, trace_name, reason, via_ceed_sc_mosaic_only`` (the CEED polarity
    records, returned under ``ceed_polarity`` by ``trace_name``). A record flagged
    ``via_ceed_sc_mosaic_only`` is in training only if the CEED_SC MOSAIC windows were;
    ``via_ceed_sc_mosaic="keep"`` leaves those records in."""
    import pandas as pd

    if via_ceed_sc_mosaic not in ("drop", "keep"):
        raise ValueError(f"via_ceed_sc_mosaic: 'drop' or 'keep', not {via_ceed_sc_mosaic!r}")
    out: dict[str, set[str]] = {}
    for f in exclusion_files(paths):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        if {"evid", "native_csv"} <= set(d.columns):
            key, name = d.native_csv, d.evid
        elif "trace_name" in d.columns:
            key, name = pd.Series("ceed_polarity", index=d.index, dtype=str), d.trace_name
        else:
            raise ValueError(f"{f}: not an exclusion list (no evid + native_csv or trace_name)")
        if via_ceed_sc_mosaic == "keep" and "via_ceed_sc_mosaic_only" in d.columns:
            keep = d.via_ceed_sc_mosaic_only.astype(int) == 0
            key, name = key[keep], name[keep]
        for ds, n in zip(key, name):
            out.setdefault(ds, set()).add(n)
    return out


def write_json(path: Path, obj) -> None:
    """Write a scorer's results as indented JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)
