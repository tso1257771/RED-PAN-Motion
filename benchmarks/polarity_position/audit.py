#!/usr/bin/env python
"""Independently audit the polarity-position benchmark caches.

The audit checks provenance, record placement, probability arrays, catalog
samples, cached phase candidates, and exact reproduction of the archived
center-position Ross and DiTingMotion predictions.  Use ``--full`` to scan
every dense probability value.  The default still recomputes candidates for a
deterministic sample of rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common

EXPECTED_RECORDS_SHA256 = "c4a86a10421d8fe516f6a59b8854bd10c769044173efe4b584183943a1040236"
EXPECTED_CHECKPOINTS = {
    "edge_rp90": "ab4e60e64cdbd8547a3fa54a51a4c1164e18cd55576ebe13e444209c9ee31e09",
    "redpan_motion": "22880bd1550fbebba6e689af3c30588b940e9c8c2473875da4b2284342cf84c9",
}
EXPECTED_PHASE_ORDER = {
    "edge_rp90": ("P,S,noise", 0, 1),
    "redpan_motion": ("P,S,noise", 0, 1),
}
EXPECTED_PREPROCESSING = {
    "edge_rp90": (
        ("demean; fourth-order zero-phase 1 Hz Butterworth high-pass; per-channel z-score"),
        "unfiltered vertical component; max-absolute-value scaling",
    ),
    "redpan_motion": (
        ("demean; fourth-order zero-phase 1 Hz Butterworth high-pass; per-channel z-score"),
        "unfiltered vertical component; max-absolute-value scaling",
    ),
}
EXPECTED_SOURCE_COMMIT: dict[str, str] = {}
# dense models run by programs outside this repository (rpm_bench.extra)
for _name, _spec in common.EXTRA_DENSE.items():
    EXPECTED_CHECKPOINTS[_name] = _spec.checkpoint_sha256
    EXPECTED_PHASE_ORDER[_name] = (
        _spec.attrs["phase_channel_order"],
        int(_spec.attrs["phase_p_channel"]),
        int(_spec.attrs["phase_s_channel"]),
    )
    EXPECTED_PREPROCESSING[_name] = (
        _spec.attrs["phase_input_preprocessing"],
        _spec.attrs["polarity_input_preprocessing"],
    )
    if _spec.source_commit:
        EXPECTED_SOURCE_COMMIT[_name] = _spec.source_commit


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_manifest(cache: Path, skip_hashes: bool) -> dict:
    manifest_path = cache.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    require(Path(manifest["output"]).resolve() == cache.resolve(), f"{cache}: manifest path")
    if not skip_hashes:
        actual = common.sha256_file(cache)
        require(actual == manifest["output_sha256"], f"{cache}: sha256 mismatch")
    return manifest


def scan_probabilities(dataset: h5py.Dataset, label: str) -> dict:
    low = np.inf
    high = -np.inf
    max_sum_error = 0.0
    for lo in range(0, len(dataset), 64):
        values = dataset[lo : lo + 64]
        require(np.isfinite(values).all(), f"{label}: nonfinite probability")
        low = min(low, float(values.min()))
        high = max(high, float(values.max()))
        max_sum_error = max(
            max_sum_error,
            float(np.max(np.abs(values.sum(axis=1, dtype=np.float64) - 1.0))),
        )
    require(low >= -1e-6 and high <= 1.0 + 1e-6, f"{label}: range {low}, {high}")
    require(max_sum_error <= 2e-6, f"{label}: class sum error {max_sum_error}")
    return {"min": low, "max": high, "max_class_sum_error": max_sum_error}


def scan_scalar_probabilities(dataset: h5py.Dataset, label: str) -> dict:
    low = np.inf
    high = -np.inf
    for lo in range(0, len(dataset), 256):
        values = dataset[lo : lo + 256]
        require(np.isfinite(values).all(), f"{label}: nonfinite probability")
        low = min(low, float(values.min()))
        high = max(high, float(values.max()))
    require(low >= -1e-6 and high <= 1.0 + 1e-6, f"{label}: range {low}, {high}")
    return {"min": low, "max": high}


def expected_dense_metadata(records: pd.DataFrame, positions: tuple[int, ...], length: int) -> dict:
    p_original = np.repeat(records.p_sample.to_numpy(dtype=np.int32), 3)
    s_original = np.repeat(records.s_sample.to_numpy(dtype=np.int32), 3)
    target_p = np.tile(np.asarray(positions, dtype=np.int32), len(records))
    target_s = target_p + s_original - p_original
    starts = p_original - target_p
    return {
        "position_index": np.tile(np.arange(3, dtype=np.int8), len(records)),
        "source_row": np.repeat(records.row.to_numpy(dtype=np.int64), 3),
        "target_p": target_p,
        "target_s": target_s,
        "source_start": starts,
        "front_pad": np.maximum(0, -starts).astype(np.int32),
        "back_pad": np.maximum(0, starts + length - 12000).astype(np.int32),
        "label": np.repeat(np.asarray(records.gt_polarity, dtype="S1"), 3),
    }


def check_candidate_row(h5: h5py.File, row: int) -> None:
    phase = h5["phase"][row]
    polarity = h5["polarity"][row]
    p_channel = int(h5.attrs["phase_p_channel"])
    s_channel = int(h5.attrs["phase_s_channel"])
    p_index, _ = find_peaks(phase[p_channel], distance=50)
    s_index, _ = find_peaks(phase[s_channel], distance=50)
    p_count = int(h5["p_peak_count"][row])
    s_count = int(h5["s_peak_count"][row])
    require(p_count == len(p_index), f"row {row}: P count")
    require(s_count == len(s_index), f"row {row}: S count")
    np.testing.assert_array_equal(h5["p_peak_index"][row, :p_count], p_index)
    np.testing.assert_array_equal(h5["s_peak_index"][row, :s_count], s_index)
    np.testing.assert_array_equal(h5["p_peak_score"][row, :p_count], phase[p_channel, p_index])
    np.testing.assert_array_equal(h5["s_peak_score"][row, :s_count], phase[s_channel, s_index])
    np.testing.assert_array_equal(h5["p_peak_polarity"][row, :p_count], polarity[:, p_index].T)
    if "event_center" in h5:
        aux = h5["event_center"][row, 0]
        stride = -(-phase.shape[-1] // len(aux))  # samples per event value
        expected_aux = aux[np.minimum(p_index // stride, len(aux) - 1)]
    else:
        expected_aux = h5["detector"][row, 0, p_index]
    np.testing.assert_array_equal(h5["p_peak_aux"][row, :p_count], expected_aux)

    p = int(h5["target_p"][row])
    s = int(h5["target_s"][row])
    np.testing.assert_array_equal(
        h5["catalog_phase"][row], [phase[p_channel, p], phase[s_channel, s]]
    )
    np.testing.assert_array_equal(h5["catalog_polarity"][row], polarity[:, p])
    if "event_center" in h5:
        stride = -(-phase.shape[-1] // h5["event_center"].shape[-1])
        expected_catalog_aux = h5["event_center"][row, 0, p // stride]
    else:
        expected_catalog_aux = h5["detector"][row, 0, p]
    require(
        h5["catalog_aux"][row] == expected_catalog_aux,
        f"row {row}: catalog auxiliary score",
    )


def check_dense(cache: Path, records: pd.DataFrame, full: bool, skip_hashes: bool) -> dict:
    manifest = check_manifest(cache, skip_hashes)
    with h5py.File(cache, "r") as h5:
        model = str(h5.attrs["model"])
        require(model in EXPECTED_CHECKPOINTS, f"{cache}: unexpected model {model}")
        positions = common.DENSE_POSITIONS[model]
        length = common.DENSE_LENGTHS[model]
        total = len(records) * 3
        require(int(h5.attrs["record_count"]) == len(records), f"{model}: record count")
        require(int(h5.attrs["flat_count"]) == total, f"{model}: flat count")
        require(int(h5.attrs["context_samples"]) == length, f"{model}: context")
        np.testing.assert_array_equal(h5.attrs["positions_samples"], positions)
        require(h5.attrs["records_sha256"] == EXPECTED_RECORDS_SHA256, f"{model}: records hash")
        require(
            h5.attrs["checkpoint_sha256"] == EXPECTED_CHECKPOINTS[model],
            f"{model}: checkpoint hash",
        )
        if model in EXPECTED_SOURCE_COMMIT:
            require(
                h5.attrs["model_source_commit"] == EXPECTED_SOURCE_COMMIT[model],
                f"{model}: source commit",
            )
        order, p_channel, s_channel = EXPECTED_PHASE_ORDER[model]
        require(h5.attrs["phase_channel_order"] == order, f"{model}: phase order")
        require(int(h5.attrs["phase_p_channel"]) == p_channel, f"{model}: P channel")
        require(int(h5.attrs["phase_s_channel"]) == s_channel, f"{model}: S channel")
        require(h5.attrs["polarity_channel_order"] == "none,up,down", f"{model}: polarity order")
        phase_preprocessing, polarity_preprocessing = EXPECTED_PREPROCESSING[model]
        require(
            h5.attrs["phase_input_preprocessing"] == phase_preprocessing,
            f"{model}: phase preprocessing",
        )
        require(
            h5.attrs["polarity_input_preprocessing"] == polarity_preprocessing,
            f"{model}: polarity preprocessing",
        )
        require(h5["phase"].shape == (total, 3, length), f"{model}: phase shape")
        require(h5["polarity"].shape == (total, 3, length), f"{model}: polarity shape")
        require(h5["completed"][:].all(), f"{model}: incomplete rows")

        expected = expected_dense_metadata(records, positions, length)
        for name, values in expected.items():
            np.testing.assert_array_equal(h5[name][:], values, err_msg=f"{model}: {name}")
        require(np.all(expected["target_s"] < length), f"{model}: S outside context")
        require(np.all(expected["target_s"] >= 0), f"{model}: negative S")

        sample_rows = np.unique(np.linspace(0, total - 1, 384, dtype=int))
        for row in sample_rows:
            check_candidate_row(h5, int(row))

        report = {
            "path": str(cache.resolve()),
            "sha256": manifest["output_sha256"],
            "records": len(records),
            "flat_rows": total,
            "sampled_candidate_rows": len(sample_rows),
            "phase_channel_order": order,
            "phase_input_preprocessing": phase_preprocessing,
            "polarity_input_preprocessing": polarity_preprocessing,
        }
        if full:
            report["phase"] = scan_probabilities(h5["phase"], f"{model}/phase")
            report["polarity"] = scan_probabilities(h5["polarity"], f"{model}/polarity")
            if "event_center" in h5:
                report["event_center"] = scan_scalar_probabilities(
                    h5["event_center"], f"{model}/event_center"
                )
            else:
                report["detector"] = scan_probabilities(h5["detector"], f"{model}/detector")
    return report


def check_short(
    cache: Path, records: pd.DataFrame, skip_hashes: bool, archived: Path | None
) -> dict:
    manifest = check_manifest(cache, skip_hashes)
    with h5py.File(cache, "r") as h5:
        model = str(h5.attrs["model"])
        require(model in common.SHORT_POSITIONS, f"{cache}: unexpected short model")
        positions = common.SHORT_POSITIONS[model]
        np.testing.assert_array_equal(h5.attrs["positions_samples"], positions)
        require(int(h5.attrs["record_count"]) == len(records), f"{model}: record count")
        require(h5.attrs["records_sha256"] == EXPECTED_RECORDS_SHA256, f"{model}: records hash")
        scores = h5["scores"][:]
        require(scores.shape == (len(records), 3, 3), f"{model}: score shape")
        require(np.isfinite(scores).all(), f"{model}: nonfinite score")
        require(scores.min() >= -1e-6 and scores.max() <= 1.0 + 1e-6, f"{model}: score range")
        np.testing.assert_array_equal(h5["source_row"][:], records.row.to_numpy())
        np.testing.assert_array_equal(h5["label"][:], np.asarray(records.gt_polarity, dtype="S1"))
        source_rows = h5["source_row"][:]
        center = scores[:, 1]

    out = {
        "path": str(cache.resolve()),
        "sha256": manifest["output_sha256"],
        "records": len(records),
    }
    if archived is None:  # the earlier catalog-P run of the same classifier, when available
        out["archived_center"] = "not checked"
        return out
    archived = pd.read_csv(archived).set_index("row").loc[source_rows]
    reference = archived[["p_up", "p_down", "p_unknown"]].to_numpy()
    difference = np.abs(center - reference)
    require(float(difference.max()) < 5.1e-7, f"{model}: archived center mismatch")
    require(
        np.array_equal(center.argmax(axis=1), reference.argmax(axis=1)),
        f"{model}: archived center classes",
    )
    out.update(
        archived_center_max_abs_difference=float(difference.max()),
        archived_center_identical_class_fraction=1.0,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records",
        type=Path,
        default=HERE / "data" / "ceed_polarity_ud_38447.csv",
    )
    parser.add_argument(
        "--archived-ross",
        type=Path,
        default=None,
        help="earlier catalog-P Ross output (table5_38447_ross_hp1.csv) to compare the centre with",
    )
    parser.add_argument(
        "--archived-ditingmotion",
        type=Path,
        default=None,
        help="earlier catalog-P DiTingMotion output (table5_38447_ditingmotion_std.csv)",
    )
    parser.add_argument("--cache-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--full", action="store_true", help="scan every dense probability")
    parser.add_argument("--skip-hashes", action="store_true", help="skip full-file SHA-256 checks")
    args = parser.parse_args()

    require(common.sha256_file(args.records) == EXPECTED_RECORDS_SHA256, "record-list hash")
    records = common.load_records(args.records, distinct=True)
    require(len(records) == 38226, "distinct record count")
    common.check_all_dense_placements(records)

    report = {
        "records_sha256": EXPECTED_RECORDS_SHA256,
        "record_count": len(records),
        "full_probability_scan": args.full,
        "models": {},
    }
    for model in ("edge_rp90", "redpan_motion", *common.EXTRA_DENSE):
        report["models"][model] = check_dense(
            args.cache_dir / f"{model}.h5", records, args.full, args.skip_hashes
        )
    for model in ("ross", "ditingmotion"):
        report["models"][model] = check_short(
            args.cache_dir / f"{model}.h5",
            records,
            args.skip_hashes,
            getattr(args, f"archived_{model}"),
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
