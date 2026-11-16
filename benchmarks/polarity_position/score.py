#!/usr/bin/env python
"""Score cached polarity-position predictions and sweep decision thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))  # rpm_bench.results, the exclusion lists

import common
from rpm_bench import extra
from rpm_bench.results import exclusion_files, read_exclusions

DISPLAY = {
    "edge_rp90": "Edge-RED-PAN-Motion",
    "redpan_motion": "RED-PAN-Motion",
    "ross": "Ross et al.",
    "ditingmotion": "DiTingMotion",
    **extra.labels(),
}


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def f1_score(precision: float, recall: float) -> float:
    if not np.isfinite(precision) or not np.isfinite(recall):
        return float("nan")
    return safe_div(2.0 * precision * recall, precision + recall)


def polarity_metrics(up: np.ndarray, down: np.ndarray, label: np.ndarray, threshold: float) -> dict:
    predicted_up = up >= down
    truth_up = label == "U"
    correct = predicted_up == truth_up
    confidence = np.maximum(up, down)
    accepted = confidence >= threshold
    return {
        "polarity_threshold": float(threshold),
        "accuracy_all": float(correct.mean()),
        "coverage": float(accepted.mean()),
        "accuracy_accepted": float(correct[accepted].mean()) if accepted.any() else float("nan"),
        "correct_record_rate": float((correct & accepted).mean()),
        "n_accepted": int(accepted.sum()),
    }


def best_label_matched_peak(
    index: np.ndarray,
    score: np.ndarray,
    count: np.ndarray,
    target: np.ndarray,
    tolerance: int,
    companion: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Highest candidate score inside the label tolerance, without a threshold."""
    n, width = index.shape
    valid_count = np.arange(width)[None, :] < count[:, None]
    within = np.abs(index.astype(np.int32) - target[:, None]) <= tolerance
    candidate = np.where(valid_count & within, score, -np.inf)
    column = np.argmax(candidate, axis=1)
    best = candidate[np.arange(n), column]
    if companion is None:
        return best, None
    selected = companion[np.arange(n), column]
    selected[~np.isfinite(best)] = np.nan
    return best, selected


def phase_metrics(best_score: np.ndarray, all_scores: np.ndarray, threshold: float) -> dict:
    matched = best_score >= threshold
    predictions = int(np.sum(np.isfinite(all_scores) & (all_scores >= threshold)))
    true_positive = int(matched.sum())
    precision = safe_div(true_positive, predictions)
    recall = float(matched.mean())
    return {
        "threshold": float(threshold),
        "true_positive": true_positive,
        "predictions": predictions,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
    }


def subset(data: dict, keep: np.ndarray) -> dict:
    """``data`` restricted to the rows ``keep`` (bool, one per row of the flat arrays)."""
    n = len(keep)
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v)
            for k, v in data.items()}  # fmt: skip


def keep_rows(
    records: Path, query: str | None, exclude=None, via_ceed_sc_mosaic: str = "drop"
) -> set[int] | None:
    """``row`` values of the distinct records that satisfy ``query`` and are not in the exclusion
    lists ``exclude`` (rpm_bench.results.read_exclusions, matched on ``trace_name``;
    ``via_ceed_sc_mosaic="keep"`` leaves in the records flagged ``via_ceed_sc_mosaic_only``).
    None when neither is given: every record."""
    if not query and not exclude:
        return None
    rec = common.load_records(records, distinct=True)
    if query:
        rec = rec.query(query)
    if exclude:
        names = read_exclusions(exclude, via_ceed_sc_mosaic).get("ceed_polarity", set())
        rec = rec[~rec.trace_name.astype(str).isin(names)]
    return set(rec.row.astype(int))


def cache_model(path: Path) -> str:
    """The model key stored in a dense cache."""
    with h5py.File(path, "r") as h5:
        return str(h5.attrs["model"])


def load_dense(path: Path, rows: set[int] | None = None) -> dict:
    with h5py.File(path, "r") as h5:
        model = str(h5.attrs["model"])
        if not h5["completed"][:].all():
            raise ValueError(f"{path} contains incomplete inference rows")
        data = {
            "model": model,
            "positions": np.asarray(h5.attrs["positions_samples"], dtype=int),
            "length": int(h5.attrs["context_samples"]),
            "position_index": h5["position_index"][:].astype(int),
            "label": h5["label"][:].astype("U1"),
            "target_p": h5["target_p"][:].astype(int),
            "target_s": h5["target_s"][:].astype(int),
            "catalog_polarity": h5["catalog_polarity"][:],
            "p_index": h5["p_peak_index"][:],
            "p_score": h5["p_peak_score"][:],
            "p_count": h5["p_peak_count"][:].astype(int),
            "p_polarity": h5["p_peak_polarity"][:],
            "s_index": h5["s_peak_index"][:],
            "s_score": h5["s_peak_score"][:],
            "s_count": h5["s_peak_count"][:].astype(int),
            "source_row": h5["source_row"][:].astype(int),
        }
    if rows is not None:
        data = subset(data, np.isin(data["source_row"], list(rows)))
    p_best, p_polarity = best_label_matched_peak(
        data["p_index"],
        data["p_score"],
        data["p_count"],
        data["target_p"],
        tolerance=50,
        companion=data["p_polarity"],
    )
    s_best, _ = best_label_matched_peak(
        data["s_index"],
        data["s_score"],
        data["s_count"],
        data["target_s"],
        tolerance=100,
    )
    data["p_best"] = p_best
    data["p_best_polarity"] = p_polarity
    data["s_best"] = s_best
    return data


def score_dense_fixed(data: dict, p_threshold: float, s_threshold: float, pol_threshold: float):
    rows = []
    for position_index, target in enumerate(data["positions"]):
        take = data["position_index"] == position_index
        label = data["label"][take]
        catalog = data["catalog_polarity"][take]
        catalog_pol = polarity_metrics(catalog[:, 1], catalog[:, 2], label, pol_threshold)
        p_phase = phase_metrics(data["p_best"][take], data["p_score"][take], p_threshold)
        s_phase = phase_metrics(data["s_best"][take], data["s_score"][take], s_threshold)
        p_match = data["p_best"][take] >= p_threshold
        model_pol = data["p_best_polarity"][take]
        up, down = model_pol[:, 1], model_pol[:, 2]
        confidence = np.maximum(up, down)
        predicted_up = up >= down
        truth_up = label == "U"
        correct = predicted_up == truth_up
        accepted = p_match & (confidence >= pol_threshold)
        row = {
            "model": data["model"],
            "model_display": DISPLAY[data["model"]],
            "position_index": position_index,
            "target_p_sample": int(target),
            "relative_position": float(target / data["length"]),
            "n": int(take.sum()),
            **{f"catalog_{k}": v for k, v in catalog_pol.items()},
            **{f"p_{k}": v for k, v in p_phase.items()},
            **{f"s_{k}": v for k, v in s_phase.items()},
            "model_p_polarity_coverage": float(accepted.mean()),
            "model_p_polarity_accuracy": (
                float(correct[accepted].mean()) if accepted.any() else float("nan")
            ),
            "model_p_correct_record_rate": float((accepted & correct).mean()),
            "model_p_n_accepted": int(accepted.sum()),
        }
        rows.append(row)
    return rows


def sweep_dense(data: dict, phase_grid: np.ndarray, polarity_grid: np.ndarray):
    rows = []
    phase_rows = []
    for position_index, target in enumerate(data["positions"]):
        take = data["position_index"] == position_index
        label = data["label"][take]
        p_best = data["p_best"][take]
        p_all = data["p_score"][take]
        s_best = data["s_best"][take]
        s_all = data["s_score"][take]
        model_pol = data["p_best_polarity"][take]
        confidence = np.maximum(model_pol[:, 1], model_pol[:, 2])
        correct = (model_pol[:, 1] >= model_pol[:, 2]) == (label == "U")
        for threshold in phase_grid:
            p_phase = phase_metrics(p_best, p_all, threshold)
            s_phase = phase_metrics(s_best, s_all, threshold)
            phase_rows.append(
                {
                    "model": data["model"],
                    "model_display": DISPLAY[data["model"]],
                    "position_index": position_index,
                    "target_p_sample": int(target),
                    "phase_threshold": float(threshold),
                    **{f"p_{k}": v for k, v in p_phase.items() if k != "threshold"},
                    **{f"s_{k}": v for k, v in s_phase.items() if k != "threshold"},
                }
            )
            matched = p_best >= threshold
            for pol_threshold in polarity_grid:
                accepted = matched & (confidence >= pol_threshold)
                rows.append(
                    {
                        "model": data["model"],
                        "model_display": DISPLAY[data["model"]],
                        "position_index": position_index,
                        "target_p_sample": int(target),
                        "p_threshold": float(threshold),
                        "polarity_threshold": float(pol_threshold),
                        "p_precision": p_phase["precision"],
                        "p_recall": p_phase["recall"],
                        "p_f1": p_phase["f1"],
                        "coverage": float(accepted.mean()),
                        "accuracy": (
                            float(correct[accepted].mean()) if accepted.any() else float("nan")
                        ),
                        "correct_record_rate": float((accepted & correct).mean()),
                        "n_accepted": int(accepted.sum()),
                    }
                )
    return rows, phase_rows


def load_short(path: Path, rows: set[int] | None = None) -> dict:
    with h5py.File(path, "r") as h5:
        data = {
            "model": str(h5.attrs["model"]),
            "positions": np.asarray(h5.attrs["positions_samples"], dtype=int),
            "length": common.SHORT_LENGTHS[str(h5.attrs["model"])],
            "label": h5["label"][:].astype("U1"),
            "scores": h5["scores"][:],
            "source_row": h5["source_row"][:].astype(int),
        }
    if rows is not None:
        data = subset(data, np.isin(data["source_row"], list(rows)))
    return data


def score_short(data: dict, polarity_grid: np.ndarray, fixed_threshold: float):
    fixed, sweep = [], []
    for position_index, target in enumerate(data["positions"]):
        scores = data["scores"][:, position_index]
        for threshold in polarity_grid:
            metrics = polarity_metrics(scores[:, 0], scores[:, 1], data["label"], threshold)
            row = {
                "model": data["model"],
                "model_display": DISPLAY[data["model"]],
                "position_index": position_index,
                "target_p_sample": int(target),
                "relative_position": float(target / data["length"]),
                "n": len(data["label"]),
                **metrics,
            }
            sweep.append(row)
            if np.isclose(threshold, fixed_threshold):
                fixed.append(
                    {
                        f"catalog_{k}"
                        if k
                        not in {
                            "model",
                            "model_display",
                            "position_index",
                            "target_p_sample",
                            "relative_position",
                            "n",
                        }
                        else k: v
                        for k, v in row.items()
                    }
                )
    return fixed, sweep


def parse_grid(text: str) -> np.ndarray:
    start, stop, step = map(float, text.split(":"))
    count = round((stop - start) / step) + 1
    return np.round(start + step * np.arange(count), 10)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edge", type=Path, required=True)
    p.add_argument("--rpm", type=Path, required=True)
    p.add_argument(
        "--extra-dense",
        type=Path,
        nargs="+",
        default=[],
        metavar="CACHE",
        help="caches of further dense models (run_dense.py --model KEY for a model of "
        "rpm_bench.extra), scored after the two RED-PAN models",
    )
    p.add_argument("--ross", type=Path, required=True)
    p.add_argument("--ditingmotion", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--phase-grid", default="0.05:0.95:0.05")
    p.add_argument("--polarity-grid", default="0.05:0.95:0.05")
    p.add_argument("--p-threshold", type=float, default=0.3)
    p.add_argument("--s-threshold", type=float, default=0.3)
    p.add_argument("--polarity-threshold", type=float, default=0.5)
    p.add_argument("--records", type=Path, default=HERE / "data" / "ceed_polarity_ud_38447.csv")
    p.add_argument(
        "--query",
        default=None,
        help="score only the records satisfying this pandas query on the record list, e.g. "
        "\"not (region == 'nc' and year < 2023)\" (without the Northern California records "
        "from before 2023)",
    )
    p.add_argument(
        "--exclude",
        nargs="+",
        type=Path,
        default=None,
        metavar="LIST",
        help="exclusion lists (CSV: row, trace_name, reason, via_ceed_sc_mosaic_only; a directory "
        "stands for its *_test_exclude.csv): score only the records not listed, e.g. those whose "
        "event is in the 90 s models' training data; combines with --query",
    )
    p.add_argument(
        "--via-ceed-sc-mosaic",
        choices=["drop", "keep"],
        default="drop",
        help="records flagged via_ceed_sc_mosaic_only in the lists: drop them (default) or keep them",
    )
    args = p.parse_args()
    rows = keep_rows(args.records, args.query, args.exclude, args.via_ceed_sc_mosaic)
    phase_grid = parse_grid(args.phase_grid)
    polarity_grid = parse_grid(args.polarity_grid)
    if not np.any(np.isclose(polarity_grid, args.polarity_threshold)):
        polarity_grid = np.sort(np.append(polarity_grid, args.polarity_threshold))

    fixed_rows, threshold_rows, phase_rows, short_rows = [], [], [], []
    for path in (args.edge, args.rpm, *args.extra_dense):
        data = load_dense(path, rows)
        fixed_rows.extend(
            score_dense_fixed(data, args.p_threshold, args.s_threshold, args.polarity_threshold)
        )
        sweep, phase_sweep = sweep_dense(data, phase_grid, polarity_grid)
        threshold_rows.extend(sweep)
        phase_rows.extend(phase_sweep)
    for path in (args.ross, args.ditingmotion):
        data = load_short(path, rows)
        fixed, sweep = score_short(data, polarity_grid, args.polarity_threshold)
        fixed_rows.extend(fixed)
        short_rows.extend(sweep)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = args.out_dir / "fixed_metrics.csv"
    pd.DataFrame(fixed_rows).to_csv(fixed_path, index=False, float_format="%.8g")
    pd.DataFrame(threshold_rows).to_csv(
        args.out_dir / "dense_threshold_sweep.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(phase_rows).to_csv(
        args.out_dir / "phase_threshold_sweep.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(short_rows).to_csv(
        args.out_dir / "short_polarity_threshold_sweep.csv", index=False, float_format="%.8g"
    )
    manifest = {
        "inputs": {
            key: {"path": str(path.resolve()), "sha256": common.sha256_file(path)}
            for key, path in {
                "edge_rp90": args.edge,
                "redpan_motion": args.rpm,
                **{cache_model(path): path for path in args.extra_dense},
                "ross": args.ross,
                "ditingmotion": args.ditingmotion,
            }.items()
        },
        "query": args.query,
        "exclude": [str(f) for f in exclusion_files(args.exclude)] if args.exclude else None,
        "via_ceed_sc_mosaic": args.via_ceed_sc_mosaic if args.exclude else None,
        "n_records": len(rows) if rows is not None else None,
        "fixed_thresholds": {
            "p": args.p_threshold,
            "s": args.s_threshold,
            "polarity": args.polarity_threshold,
            "p_tolerance_seconds": 0.5,
            "s_tolerance_seconds": 1.0,
        },
        "phase_grid": phase_grid.tolist(),
        "polarity_grid": polarity_grid.tolist(),
        "fixed_metrics_sha256": common.sha256_file(fixed_path),
    }
    with open(args.out_dir / "score_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(pd.DataFrame(fixed_rows).to_string(index=False))


if __name__ == "__main__":
    main()
