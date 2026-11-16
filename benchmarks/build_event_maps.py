#!/usr/bin/env python
"""Write the record -> event maps the bootstrap intervals resample by (rpm_bench/stats.py).

STEAD, GeoNet and CREW record names do not contain the event, so the event is read from the source
metadata and written to ``<results_root>/events/<dataset>.csv`` (columns ``record``, ``event``):

  stead   merge.csv of ``stead_root``: trace_name -> source_id
  geonet  event_dataset/metadata/metadata_events_<year>.csv of ``geonet_source_root``: trace_name ->
          the first event column found (``--geonet-event-col``, else source_id, event_id, ...)
  crew    metadata<chunk>.csv of ``crew_root``: <chunk>/<trace_name> -> source_id

TW, INSTANCE, ROMPLUS, RoSE and CEED names contain the event, so they need no map. With ``--check``, the
script also reports, for each dataset scored by Table III and Fig. 3, how many records the native
rows of ``--check-model`` map to how many events (the CREW test windows: 47,678 records from 18,497
events).

    python build_event_maps.py --config config.yaml --check
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
from builder import sources
from rpm_bench import config, stats
from rpm_bench.results import SHARED_SETS, native_csv

GEONET_EVENT_COLS = ("source_id", "event_id", "source_event_id", "evid", "source_origin_time")


def stead_map(cfg) -> pd.DataFrame:
    f = cfg["stead_root"] / "merge.csv"
    d = pd.read_csv(f, usecols=["trace_name", "source_id"], dtype=str, low_memory=False)
    d = d.dropna()
    return pd.DataFrame(dict(record=d.trace_name, event=d.source_id))


def geonet_map(cfg, col: str | None) -> pd.DataFrame:
    files = sorted((cfg["geonet_source_root"] / "event_dataset" / "metadata").glob(
        "metadata_events_*.csv"))  # fmt: skip
    if not files:
        raise SystemExit(f"no metadata_events_*.csv under {cfg['geonet_source_root']}")
    out = []
    for f in files:
        head = pd.read_csv(f, nrows=0).columns
        use = col or next((c for c in GEONET_EVENT_COLS if c in head), None)
        if use is None or use not in head:
            raise SystemExit(f"{f}: no event column among {GEONET_EVENT_COLS}; "
                             f"columns are {list(head)} (set --geonet-event-col)")  # fmt: skip
        d = pd.read_csv(f, usecols=["trace_name", use], dtype=str, low_memory=False).dropna()
        logging.info("%s: %d traces, event column %s", f.name, len(d), use)
        out.append(pd.DataFrame(dict(record=d.trace_name, event=d[use])))
    return pd.concat(out, ignore_index=True)


def crew_map(cfg) -> pd.DataFrame:
    root = cfg["crew_root"]
    files = sorted(root.glob("metadata*.csv"))
    if not files:
        raise SystemExit(f"no metadata*.csv under {root} (config key crew_root)")
    out = []
    for f in files:
        chunk = f.stem.removeprefix("metadata")
        d = pd.read_csv(f, usecols=["trace_name", "source_id"], dtype=str, low_memory=False)
        d = d.dropna()
        out.append(pd.DataFrame(dict(record=chunk + "/" + d.trace_name, event=d.source_id)))
    return pd.concat(out, ignore_index=True)


def check(cfg, model: str) -> dict:
    """Records and events of each Table III dataset in the native rows of ``model``."""
    names = {}
    for ds in SHARED_SETS:
        f = native_csv(cfg, model, ds)
        if not f.exists():
            logging.warning("%s not found; %s not checked", f, ds)
            continue
        d = pd.read_csv(f, usecols=["evid", "label_type"], dtype=str)
        names[ds] = d.evid[d.label_type == "earthquake"].drop_duplicates().tolist()
    return stats.event_key_report(cfg, names)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_arg(p)
    p.add_argument("--datasets", nargs="+", default=["stead", "geonet", "crew"],
                   choices=["stead", "geonet", "crew"])  # fmt: skip
    p.add_argument("--geonet-event-col", default=None, help="event column of the GeoNet metadata")
    p.add_argument("--check", action="store_true", help="report records and events per dataset")
    p.add_argument("--check-model", default="edge", help="native rows used by --check")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = sources.load(args.config)
    out_dir = config.results_dir(cfg, "events")
    build = {"stead": stead_map, "geonet": lambda c: geonet_map(c, args.geonet_event_col),
             "crew": crew_map}  # fmt: skip
    for ds in args.datasets:
        d = build[ds](cfg).drop_duplicates("record")
        d.to_csv(out_dir / f"{ds}.csv", index=False)
        logging.info("%s: %d records, %d events -> %s", ds, len(d), d.event.nunique(),
                     out_dir / f"{ds}.csv")  # fmt: skip
    if args.check:
        rep = check(cfg, args.check_model)
        print(json.dumps(rep, indent=1))
        with open(out_dir / "check.json", "w") as fh:
            json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
