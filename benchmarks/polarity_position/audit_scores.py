#!/usr/bin/env python
"""Independently check fixed metrics and threshold-sweep invariants."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))  # benchmarks/: rpm_bench
from rpm_bench import extra

DENSE = ("edge_rp90", "redpan_motion", *extra.dense_polarity())
SHORT = ("ross", "ditingmotion")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_candidate(
    index: np.ndarray,
    score: np.ndarray,
    count: np.ndarray,
    target: np.ndarray,
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray]:
    columns = np.arange(index.shape[1])[None, :]
    valid = columns < count[:, None]
    near = np.abs(index.astype(np.int32) - target[:, None]) <= tolerance
    ranked = np.where(valid & near, score, -np.inf)
    selected_column = np.argmax(ranked, axis=1)
    selected_score = ranked[np.arange(len(ranked)), selected_column]
    return selected_score, selected_column


def polarity_summary(up: np.ndarray, down: np.ndarray, labels: np.ndarray) -> dict:
    correct = (up >= down) == (labels == "U")
    accepted = np.maximum(up, down) >= 0.5
    return {
        "accuracy_all": float(correct.mean()),
        "coverage": float(accepted.mean()),
        "accuracy_accepted": float(correct[accepted].mean()),
        "correct_record_rate": float((accepted & correct).mean()),
        "n_accepted": int(accepted.sum()),
    }


def recompute_dense(path: Path) -> list[dict]:
    rows: list[dict] = []
    with h5py.File(path, "r") as h5:
        model = str(h5.attrs["model"])
        position_index = h5["position_index"][:]
        labels = h5["label"][:].astype("U1")
        targets_p = h5["target_p"][:]
        targets_s = h5["target_s"][:]
        p_score, p_column = selected_candidate(
            h5["p_peak_index"][:],
            h5["p_peak_score"][:],
            h5["p_peak_count"][:],
            targets_p,
            50,
        )
        s_score, _ = selected_candidate(
            h5["s_peak_index"][:],
            h5["s_peak_score"][:],
            h5["s_peak_count"][:],
            targets_s,
            100,
        )
        polarity = h5["p_peak_polarity"][:]
        picked_polarity = polarity[np.arange(len(polarity)), p_column]
        catalog = h5["catalog_polarity"][:]
        positions = np.asarray(h5.attrs["positions_samples"], dtype=int)

    for position, target in enumerate(positions):
        take = position_index == position
        catalog_summary = polarity_summary(catalog[take, 1], catalog[take, 2], labels[take])
        p_match = p_score[take] >= 0.3
        s_match = s_score[take] >= 0.3
        picked = picked_polarity[take]
        confidence = np.maximum(picked[:, 1], picked[:, 2])
        correct = (picked[:, 1] >= picked[:, 2]) == (labels[take] == "U")
        accepted = p_match & (confidence >= 0.5)
        rows.append(
            {
                "model": model,
                "position_index": position,
                "target_p_sample": int(target),
                "catalog_accuracy_all": catalog_summary["accuracy_all"],
                "catalog_coverage": catalog_summary["coverage"],
                "catalog_accuracy_accepted": catalog_summary["accuracy_accepted"],
                "catalog_correct_record_rate": catalog_summary["correct_record_rate"],
                "catalog_n_accepted": catalog_summary["n_accepted"],
                "p_recall": float(p_match.mean()),
                "s_recall": float(s_match.mean()),
                "model_p_polarity_coverage": float(accepted.mean()),
                "model_p_polarity_accuracy": float(correct[accepted].mean()),
                "model_p_correct_record_rate": float((accepted & correct).mean()),
                "model_p_n_accepted": int(accepted.sum()),
            }
        )
    return rows


def recompute_short(path: Path) -> list[dict]:
    rows: list[dict] = []
    with h5py.File(path, "r") as h5:
        model = str(h5.attrs["model"])
        positions = np.asarray(h5.attrs["positions_samples"], dtype=int)
        labels = h5["label"][:].astype("U1")
        scores = h5["scores"][:]
    for position, target in enumerate(positions):
        summary = polarity_summary(scores[:, position, 0], scores[:, position, 1], labels)
        rows.append(
            {
                "model": model,
                "position_index": position,
                "target_p_sample": int(target),
                **{f"catalog_{key}": value for key, value in summary.items()},
            }
        )
    return rows


def compare_fixed(expected: pd.DataFrame, observed: pd.DataFrame) -> float:
    keys = ["model", "position_index"]
    merged = expected.merge(observed, on=keys, suffixes=("_saved", "_audit"), validate="one_to_one")
    require(len(merged) == 15, "fixed metrics must have fifteen model-position rows")
    columns = [
        "target_p_sample",
        "catalog_accuracy_all",
        "catalog_coverage",
        "catalog_accuracy_accepted",
        "catalog_correct_record_rate",
        "catalog_n_accepted",
        "p_recall",
        "s_recall",
        "model_p_polarity_coverage",
        "model_p_polarity_accuracy",
        "model_p_correct_record_rate",
        "model_p_n_accepted",
    ]
    max_difference = 0.0
    for column in columns:
        saved = merged[f"{column}_saved"].to_numpy(dtype=float)
        audit = merged[f"{column}_audit"].to_numpy(dtype=float)
        finite = np.isfinite(saved) | np.isfinite(audit)
        difference = np.abs(saved[finite] - audit[finite])
        if difference.size:
            max_difference = max(max_difference, float(difference.max()))
        np.testing.assert_allclose(saved, audit, rtol=0.0, atol=5e-8, equal_nan=True)
    return max_difference


def check_nonincreasing(frame: pd.DataFrame, group: list[str], order: str, value: str) -> None:
    for _, rows in frame.groupby(group, dropna=False):
        values = rows.sort_values(order)[value].to_numpy(dtype=float)
        require(np.all(np.diff(values) <= 1e-12), f"{value} must not increase with {order}")


def check_sweeps(results: Path, fixed: pd.DataFrame) -> dict:
    dense = pd.read_csv(results / "dense_threshold_sweep.csv")
    phase = pd.read_csv(results / "phase_threshold_sweep.csv")
    short = pd.read_csv(results / "short_polarity_threshold_sweep.csv")
    require(len(dense) == 3 * 3 * 19 * 19, "dense sweep row count")
    require(len(phase) == 3 * 3 * 19, "phase sweep row count")
    require(len(short) == 2 * 3 * 19, "short sweep row count")
    require(
        not dense.duplicated(
            ["model", "position_index", "p_threshold", "polarity_threshold"]
        ).any(),
        "duplicate dense sweep key",
    )
    require(
        not phase.duplicated(["model", "position_index", "phase_threshold"]).any(),
        "duplicate phase sweep key",
    )
    require(
        not short.duplicated(["model", "position_index", "polarity_threshold"]).any(),
        "duplicate short sweep key",
    )
    check_nonincreasing(
        dense,
        ["model", "position_index", "p_threshold"],
        "polarity_threshold",
        "coverage",
    )
    check_nonincreasing(
        dense,
        ["model", "position_index", "polarity_threshold"],
        "p_threshold",
        "coverage",
    )
    check_nonincreasing(short, ["model", "position_index"], "polarity_threshold", "coverage")
    check_nonincreasing(phase, ["model", "position_index"], "phase_threshold", "p_recall")
    check_nonincreasing(phase, ["model", "position_index"], "phase_threshold", "s_recall")

    dense_fixed = dense[
        np.isclose(dense.p_threshold, 0.3) & np.isclose(dense.polarity_threshold, 0.5)
    ]
    expected_dense = fixed[fixed.model.isin(DENSE)]
    joined = expected_dense.merge(
        dense_fixed,
        on=["model", "position_index"],
        validate="one_to_one",
        suffixes=("_fixed", "_sweep"),
    )
    for fixed_column, sweep_column in (
        ("model_p_polarity_coverage", "coverage"),
        ("model_p_polarity_accuracy", "accuracy"),
        ("model_p_correct_record_rate", "correct_record_rate"),
        ("model_p_n_accepted", "n_accepted"),
    ):
        np.testing.assert_allclose(
            joined[fixed_column],
            joined[sweep_column],
            rtol=0.0,
            atol=5e-8,
        )
    return {
        "dense_rows": len(dense),
        "phase_rows": len(phase),
        "short_rows": len(short),
        "monotonic_threshold_checks": True,
        "fixed_dense_rows_match_sweep": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(__file__).resolve().parent / "outputs"
    )
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    observed_rows: list[dict] = []
    for model in DENSE:
        observed_rows.extend(recompute_dense(args.cache_dir / f"{model}.h5"))
    for model in SHORT:
        observed_rows.extend(recompute_short(args.cache_dir / f"{model}.h5"))
    observed = pd.DataFrame(observed_rows)
    fixed_path = args.results / "fixed_metrics.csv"
    fixed = pd.read_csv(fixed_path)
    max_difference = compare_fixed(fixed, observed)
    sweep_report = check_sweeps(args.results, fixed)
    manifest = json.loads((args.results / "score_manifest.json").read_text())
    require(manifest["fixed_metrics_sha256"] == sha256(fixed_path), "fixed-metric hash")
    report = {
        "fixed_rows": len(fixed),
        "fixed_metrics_sha256": sha256(fixed_path),
        "maximum_fixed_metric_difference": max_difference,
        **sweep_report,
    }
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
