"""Bootstrap intervals for the scores of the scorers (Table II, Fig. 3, the static test).

Records of one earthquake are correlated (one event, several stations), so earthquake records are
resampled by event: the events of a dataset are drawn with replacement and each drawn event brings
all of its records. Noise records are resampled one by one. Earthquakes and noise are drawn
independently, and every model is scored on the same draws, so the interval of a difference between
two models is paired. Datasets are drawn independently, and a macro score is the mean over datasets
of each draw.

``event_key`` maps a record name of a dataset to its event. The event is read from the name for
TW (``<split>_<year>_<jday>_<evid>_...``), INSTANCE (``singleEQ_<source_id>.<station>..._<start>``),
ROMPLUS (``<category>_<year>_<event>_<station>``), RoSE (``<year>_<event>_<station>``, whose
``<year>_<event>`` is the RoSE ``source_id``) and CEED (``singleEQ_<event>_<station>``). STEAD,
GeoNet and CREW names do not contain the event, so ``build_event_maps.py`` writes
``<results_root>/events/<dataset>.csv`` (``record``, ``event``) from the source metadata (STEAD
``source_id`` of merge.csv; GeoNet event of the metadata_events files; CREW ``source_id`` of the
SeisBench metadata) and ``event_map`` reads it. A record whose event is unknown is its own event;
``event_key_report`` counts records, events and such records, to check the rules against known event
counts (the 47,678 CREW test windows come from 18,497 events).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 1000
SEED = 0
CHUNK = 50  # replicates per block (memory: CHUNK x number of events)

# datasets whose record names do not contain the event: they need events/<dataset>.csv
MAPPED = {"stead": "stead", "stead_h5": "stead", "geonet": "geonet", "crew": "crew"}
_CREW = re.compile(r"^[A-Za-z]+_chunk(?P<chunk>[^_]+)_(?P<trace>.+)_s\d+$")
_CREW_BUCKET = re.compile(r"^(bucket\d+)\$")


def record_key(dataset: str, name: str) -> str:
    """The key of a record in events/<dataset>.csv: the STEAD trace name, the GeoNet trace name, or
    ``<chunk>/<trace_name>`` for CREW (archive names carry a category and position prefix)."""
    if dataset in ("stead", "stead_h5"):
        return name.removeprefix("singleEQ_")
    if dataset == "geonet":  # archive: singleEQ_<year>_<trace>; holdout: <trace>
        m = re.match(r"^singleEQ_\d{4}_(.+)$", name)
        return m.group(1) if m else name
    if dataset == "crew":
        m = _CREW.match(name)
        return f"{m['chunk']}/{m['trace']}" if m else name
    return name


def event_key(dataset: str, name: str, ev_map: dict | None = None) -> str:
    """Event of a record ``name`` of ``dataset``; the name itself when it cannot be found."""
    if dataset in MAPPED:
        key = record_key(dataset, name)
        if ev_map and key in ev_map:
            return str(ev_map[key])
        if dataset == "crew":  # the adapter's own fallback: chunk and bucket
            chunk, _, trace = key.partition("/")
            b = _CREW_BUCKET.match(trace)
            return f"{chunk}/{b.group(1)}" if b else name
        return name
    tok = name.split("_")
    if dataset == "tw" and len(tok) >= 5:
        return "_".join(tok[1:4])  # year, julian day, catalogue event id
    if dataset == "instance" and name.startswith("singleEQ_"):
        return name.removeprefix("singleEQ_").split(".")[0]
    if dataset == "romplus" and len(tok) >= 4:
        _, year, rest = name.split("_", 2)
        return f"{year}_{rest.rsplit('_', 1)[0]}"
    if dataset == "rose" and len(tok) >= 3:
        return name.rsplit("_", 1)[0]
    if dataset in ("ceed_nc", "ceed_sc") and len(tok) >= 3:
        return tok[1]
    return name


def event_map(cfg: dict, dataset: str) -> dict | None:
    """``record -> event`` of events/<dataset>.csv, or None (with a warning) for a dataset that
    needs one and has none."""
    if dataset not in MAPPED:
        return None
    f = Path(cfg["results_root"]) / "events" / f"{MAPPED[dataset]}.csv"
    if not f.exists():
        logging.warning("%s not found (build_event_maps.py): %s records are resampled one by one"
                        " where the event is unknown", f, dataset)  # fmt: skip
        return None
    d = pd.read_csv(f, dtype=str)
    return dict(zip(d.record, d.event))


def events(cfg: dict, dataset: str, names) -> list[str]:
    """Events of the records ``names`` of ``dataset``."""
    m = event_map(cfg, dataset)
    return [event_key(dataset, str(n), m) for n in names]


def event_key_report(cfg: dict, names_by_dataset: dict[str, list[str]]) -> dict:
    """{dataset: {records, events, own_event}} (``own_event``: records that are their own event)."""
    out = {}
    for ds, names in names_by_dataset.items():
        keys = events(cfg, ds, names)
        out[ds] = dict(
            records=len(names),
            events=len(set(keys)),
            own_event=int(sum(k == str(n) for k, n in zip(keys, names))),
        )
    return out


def _cluster_sums(ok: np.ndarray, groups: np.ndarray):
    """Per-event sums of ``ok`` (models x records) and per-event record counts."""
    codes, uniq = pd.factorize(pd.Series(groups), sort=False)
    n_ev = len(uniq)
    sums = np.stack([np.bincount(codes, weights=row.astype(float), minlength=n_ev) for row in ok])
    counts = np.bincount(codes, minlength=n_ev).astype(float)
    return sums, counts


def _draw_counts(rng, n_items: int, n_rep: int) -> np.ndarray:
    """Multinomial bootstrap counts (n_rep x n_items): how often each item is drawn."""
    idx = rng.integers(0, n_items, size=(n_rep, n_items))
    flat = (np.arange(n_rep)[:, None] * n_items + idx).ravel()
    return np.bincount(flat, minlength=n_rep * n_items).reshape(n_rep, n_items).astype(np.float32)


def boot_counts(eq_ok: np.ndarray, eq_events, nz_fp: np.ndarray | None, rng, n_boot: int = N_BOOT):
    """Bootstrap replicates of (TP, number of earthquakes, FP) for M aligned models.

    ``eq_ok``: (M, n_eq) bool, a true positive per earthquake record; ``eq_events``: (n_eq,) event of
    each record; ``nz_fp``: (M, n_noise) bool, a false positive per noise record, or None.
    Returns three arrays of shape (M, n_boot), (n_boot,) and (M, n_boot).
    """
    eq_ok = np.atleast_2d(np.asarray(eq_ok, dtype=bool))
    M = eq_ok.shape[0]
    sums, counts = _cluster_sums(eq_ok, np.asarray(eq_events))
    nz = None if nz_fp is None or np.size(nz_fp) == 0 else np.atleast_2d(nz_fp).astype(float)
    tp = np.zeros((M, n_boot))
    n = np.zeros(n_boot)
    fp = np.zeros((M, n_boot))
    for b0 in range(0, n_boot, CHUNK):
        k = min(CHUNK, n_boot - b0)
        w = _draw_counts(rng, len(counts), k)  # k x events
        tp[:, b0 : b0 + k] = sums @ w.T
        n[b0 : b0 + k] = w @ counts
        if nz is not None:
            v = _draw_counts(rng, nz.shape[1], k)  # k x noise records
            fp[:, b0 : b0 + k] = nz @ v.T
    return tp, n, fp


def boot_noise(nz_fp: np.ndarray, rng, n_boot: int = N_BOOT) -> np.ndarray:
    """Bootstrap replicates (M, n_boot) of the false positive counts of M aligned models; noise
    records are drawn one by one."""
    nz = np.atleast_2d(nz_fp).astype(float)
    fp = np.zeros((nz.shape[0], n_boot))
    for b0 in range(0, n_boot, CHUNK):
        k = min(CHUNK, n_boot - b0)
        fp[:, b0 : b0 + k] = nz @ _draw_counts(rng, nz.shape[1], k).T
    return fp


def f1_from_counts(tp, n_eq, fp):
    """F1 = 2 TP / (2 TP + FP + FN), with FN = n_eq - TP (broadcasts over replicates)."""
    tp = np.asarray(tp, dtype=float)
    den = tp + n_eq + fp  # 2TP + FP + FN = TP + n_eq + FP
    return np.divide(2 * tp, den, out=np.zeros_like(tp + den), where=den > 0)


def interval(reps: np.ndarray, alpha: float = 0.05) -> list[float]:
    """Percentile interval of bootstrap replicates (last axis)."""
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=-1)
    return [float(lo), float(hi)] if np.ndim(lo) == 0 else [lo.tolist(), hi.tolist()]


def summarize(reps: dict[str, np.ndarray], ref: str | None = None, alpha: float = 0.05) -> dict:
    """{model: {ci: [lo, hi], diff_vs_ref: {mean, ci, p_le_0}}} from replicates per model; the
    difference is model minus ``ref`` on the same draws (``p_le_0``: share of draws <= 0)."""
    out = {}
    for m, r in reps.items():
        d = {"ci": interval(r, alpha)}
        if ref is not None and m != ref and ref in reps:
            diff = r - reps[ref]
            d["diff_vs_" + ref] = dict(
                mean=float(diff.mean()), ci=interval(diff, alpha), p_le_0=float((diff <= 0).mean())
            )
        out[m] = d
    return out


def rng_for(*parts) -> np.random.Generator:
    """A generator seeded from ``SEED`` and the given labels, so each dataset and bin always gets the
    same draws whatever else is scored."""
    return np.random.default_rng([SEED, *[sum(map(ord, str(p))) for p in parts]])
