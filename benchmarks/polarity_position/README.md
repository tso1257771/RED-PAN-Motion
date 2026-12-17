# First-motion polarity benchmark with shifted P arrivals

This benchmark tests 38,226 distinct CEED records from 2021 to 2023 with an
up or down first-motion label.

## Table III of the manuscript

`run_moved.py` cuts the input window so that the catalog P lies 0 to 0.5 s
before or after its reference position, in steps of 0.1 s. The reference is
22.5 s after the window start for the two 90 s models and the window center
for Ross et al. and DiTingMotion. `score_moved.py` prints the table:

- A model with a picker is read at its own P pick, the highest P peak within
  0.5 s of the catalog P. The P pick and the larger of the up and down
  probabilities must each be at least 0.3.
- Ross et al. and DiTingMotion have no picker. Only their polarity is scored,
  and the larger of up and down must be at least 0.3.
- Recall is the number of records with the correct polarity over all records.
  Precision is the same number over the records with a polarity.
- The last three columns (precision, recall, F1) are at the P pick in the
  window that is not moved. The classifiers receive the Edge-RED-PAN-Motion
  picks (`run_short.py --p-from-cache`).

The window that is not moved has the same fill as position 2 below. The rest of
this page describes the earlier test at three P positions, whose programs and
windows are used here too. It is not in the manuscript of December 2026.

## The test at three P positions

Each record is evaluated at three prescribed P
positions. The saved predictions are not thresholded, so phase and polarity
thresholds can be changed without repeating inference.

Three scores are computed: polarity at the catalog P for every model,
polarity at each dense model's own P pick, and a two-stage score in which Ross
et al. and DiTingMotion read the polarity at the Edge-RED-PAN-Motion P pick.
Each score can be restricted to a subset of the records (`--query`) or computed
without the records whose event is in the training data (`--exclude`).

## Models and evaluation paths

| Model | Input used here | Outputs available from the released model | Inference used here | P positions | Benchmark scores |
|---|---:|---|---|---|---|
| Edge-RED-PAN-Motion | 90 s, 3 components | Samplewise P, S, and noise probabilities; event and noise probabilities; none, up, and down probabilities | One full-window pass. The phase and event branches receive a demeaned, zero-phase 1 Hz high-pass signal with per-channel standardization. The polarity branch receives the unfiltered vertical component with max-absolute scaling. | 11.25, 22.50, and 33.75 s. These are 25%, 50%, and 75% of the first half. | Polarity at catalog P. P and S recall. Polarity at the model P pick. |
| RED-PAN-Motion | 90 s, 3 components | Samplewise P, S, and noise probabilities; event and noise probabilities; none, up, and down probabilities | Same split preprocessing and full-window pass as Edge-RED-PAN-Motion. | 11.25, 22.50, and 33.75 s | Same three scores as Edge-RED-PAN-Motion. |
| Ross et al. | 4 s, vertical component | Up, down, and unknown probabilities from the released first-motion CNN | The full vertical record is linearly detrended and passed through the released-data 1 Hz causal high-pass filter. The 4 s crop is peak-normalized. This network requires a supplied P arrival and does not return P or S picks. | 1.5, 2.0, and 2.5 s | Polarity at catalog P. Polarity at the Edge-RED-PAN-Motion P pick. |
| DiTingMotion | 1.28 s, vertical waveform and its sign-change feature | Up, down, and uncertain polarity scores, plus impulsive, emergent, and uncertain clarity scores | The released inference preprocessing is used. The record is demeaned, detrended, and tapered. The crop is standardized. The sign-change feature stays anchored at the model's expected center. This model requires a supplied P arrival and does not return P or S picks. | 25%, 50%, and 75% of the full input | Polarity at catalog P. Polarity at the Edge-RED-PAN-Motion P pick. |

The Ross et al. benchmark uses the released polarity network, not a phase
picker. DiTingMotion also has no phase-picking output. Their absence from the
own-pick score is therefore a model capability difference, not a failed pick.
The two-stage score gives them the Edge-RED-PAN-Motion P picks instead.

Dense models that other programs run are declared through `rpm_bench.extra`
(`../rpm_bench/extra.py`). `run_dense.py --model KEY` writes their cache, and
`score.py --extra-dense CACHE`, `audit.py`, `audit_scores.py` and `plot.py`
read it like the two RED-PAN caches.

## Window construction

- The record list is `data/ceed_polarity_ud_38447.csv` (38,447 rows).
- The 221 repeated rows are removed before inference. This leaves 38,226
  records.
- All dense-model windows contain both the catalog P and S arrivals. The
  largest S-P time is 47.94 s.
- When a shifted context extends beyond a record, the missing samples are
  filled with deterministic noise made from the pre-P data. The fill matches
  the pre-P mean, standard deviation, and amplitude spectrum. It is not a
  constant or median pad.
- The random seed is derived from the trace name, model, position, channel,
  and padded side. A record therefore has the same fill regardless of batch
  order.
- A dense model of `rpm_bench.extra` sets its own window length and P
  positions.

## Scoring rules

### Catalog-P polarity

Every model is read at the catalog P sample. The predicted class is the
larger of the up and down outputs. Accuracy over all records has no confidence
rejection. Coverage and accepted accuracy use the larger up or down output as
the confidence.

### Matched phase picks

For each dense model, all local P and S maxima are cached without a probability
threshold. The selected P is the highest P candidate within 0.5 s of catalog
P. The selected S is the highest S candidate within 1.0 s of catalog S. A
phase is missed if no candidate in the tolerance exceeds the selected phase
threshold.

The fixed manuscript score uses a phase threshold of 0.3. Candidate precision
is also saved, but it is not used in the manuscript figure because a CEED
record can contain unlabeled secondary events.

### Polarity at the model P pick

The operational score requires both conditions below.

1. A matched P candidate has a P probability of at least 0.3.
2. The larger up or down probability at that candidate is at least 0.5.

The fraction of all 38,226 records that satisfies both conditions is the joint
coverage. Polarity accuracy is computed among these accepted records. Their
product is the correct-record rate. A missed P and a low confidence polarity
both count as failures. Joint coverage is not phase-pick recall.

### Two-stage polarity at the Edge-RED-PAN-Motion P pick

`run_short.py --p-from-cache outputs/edge_rp90.h5` places the Ross et al. and
DiTingMotion windows on the Edge-RED-PAN-Motion P pick at position 2 instead
of the catalog P. The pick is the one used above: the highest P candidate
within 0.5 s of the catalog P, with a P probability of at least 0.3. Records
without such a pick are read at the catalog P, flagged with `has_pick = 0`,
and counted as failures.

`score_at_pick.py` scores the Edge-RED-PAN-Motion polarity head and the two
classifiers on the same picks. It stops if the picks of the three sources
differ. It reports, at each polarity threshold:

| Column | Meaning |
|---|---|
| `coverage` | Records with a pick and a larger up or down output at or above the threshold, over all records |
| `accuracy` | Correct up or down among those records |
| `correct_record_rate` | Coverage times accuracy |
| `accuracy_picked` | Correct up or down among all records with a pick, without a confidence threshold |

### A subset of the records

`score.py` and `score_at_pick.py` take `--query`, a pandas query on the record
list (columns such as `region` and `year`). For example,
`--query "not (region == 'nc' and year < 2023)"` leaves out the Northern
California records from before 2023. The query is applied to the record list,
so every model is scored on the same records.

### Records whose event is in the 90 s models' training data

`score.py` and `score_at_pick.py` take `--exclude LIST...`: exclusion lists of
`row, trace_name, reason, via_ceed_sc_mosaic_only`, matched on `trace_name`,
such as a list of the records whose event is in a CEED_NC MOSAIC training or
validation window. Rows flagged `via_ceed_sc_mosaic_only` are in a CEED_SC
MOSAIC window only, and `--via-ceed-sc-mosaic keep` leaves them in. The option
combines with `--query`, and every model is scored on the same records. The
manifest records the lists and the record count.

## Saved predictions and score files

The `outputs/` directory holds the large unthresholded HDF5 files. It is
excluded from version control.

Dense-model files contain:

- full float32 phase and polarity probabilities for every sample
- detector probabilities for the RED-PAN-Motion models, or an event output
  (`event_center`) for a dense model that gives one instead
- phase and polarity values at the catalog arrivals
- every local P and S maximum separated by at least 0.5 s
- polarity and event or detector values at each P candidate
- source row, target P and S samples, crop start, and pad lengths

Short-model files contain all three up, down, and unknown scores at each of the
three positions. The DiTingMotion file also contains its clarity scores.

The scorers write:

| File | Contents |
|---|---|
| `fixed_metrics.csv` | Fixed phase threshold 0.3 and polarity threshold 0.5 |
| `dense_threshold_sweep.csv` | Joint P-threshold and polarity-threshold sweep |
| `phase_threshold_sweep.csv` | P and S scores over phase thresholds |
| `short_polarity_threshold_sweep.csv` | Ross and DiTingMotion polarity sweep |
| `score_manifest.json` | Input hashes, tolerances, fixed thresholds, and grids |
| `audit_report.json` | `audit.py`: independent full-cache audit |
| `score_audit_report.json` | `audit_scores.py`: independent metric recomputation and sweep checks |
| `at_pick_metrics.csv`, `at_pick_sweep.csv`, `at_pick_manifest.json` | `score_at_pick.py` at polarity threshold 0.5 and over the polarity grid |
| `fig4_polarity_position.pdf` | `plot.py` output from `fixed_metrics.csv` |

The phase and polarity grids run from 0.05 to 0.95 in steps of 0.05.

## Model files

| Model | Weight or checkpoint SHA-256 |
|---|---|
| Edge-RED-PAN-Motion | `ab4e60e64cdbd8547a3fa54a51a4c1164e18cd55576ebe13e444209c9ee31e09` |
| RED-PAN-Motion | `22880bd1550fbebba6e689af3c30588b940e9c8c2473875da4b2284342cf84c9` |
| Ross et al. | JSON: `47f678868208ce9f8127755c1e74c131c16f419db6fb2c935d136c161bba08fc`; weights: `87290a37e3b51d6604f1a4ff61968b4fa2a5bc46901d91b239d2f8cd9ea3218d` |
| DiTingMotion | `81204e86b9f07fed13d7dd796331883f07b13c4b6494b2b6e374a30fb0a0aee6` |

The record-list SHA-256 is
`c4a86a10421d8fe516f6a59b8854bd10c769044173efe4b584183943a1040236`.

## Reproduction

The commands run from this directory. The data locations come from the
harness configuration (`../config.example.yaml`):

| Key | Used by | Contents |
|---|---|---|
| `ceed_cache` | all runners | SeisBench CEED cache (`metadata<region><year>.csv`, `waveforms<region><year>.hdf5`) |
| `ross_json`, `ross_h5` | `run_short.py --model ross` | Released Ross et al. model files |
| `ditingmotion_h5` | `run_short.py --model ditingmotion` | Released DiTingMotion weights |

The third-party weights are not redistributed. The Ross et al. files are
`model_fm.json` and `model_fm_best.hdf5` from the SCEDC deep-learning page
(https://scedc.caltech.edu/data/deeplearning.html). The DiTingMotion file is
`models/DiTingMotionJul.hdf5` from https://github.com/mingzhaochina/DiTing-FOCALFLOW
at commit `0ee3a551`. The SHA-256 values above identify the files used.

The dense models use the project PyTorch environment. The short models use a
separate TensorFlow environment: Python 3.11, tensorflow-cpu 2.15.1, numpy
1.26.4, h5py, scipy, pandas, obspy, and tqdm. That environment does not need
PyTorch. Without PyYAML, pass every path to `run_short.py` instead of
`--config`.

```bash
CFG=../config.yaml
# Table III (the files *_at_edge_pick.h5 come from the commands below)
python run_moved.py --config $CFG --model edge_rp90 --out outputs/edge_rp90_moved.npz
python run_moved.py --config $CFG --model redpan_motion --out outputs/redpan_motion_moved.npz
# in the TensorFlow environment
python run_moved.py --config $CFG --model ross --out outputs/ross_moved.npz
python run_moved.py --config $CFG --model ditingmotion --out outputs/ditingmotion_moved.npz
python score_moved.py --runs outputs/*_moved.npz --out results/table3.csv \
  --at-pick outputs/ross_at_edge_pick.h5 outputs/ditingmotion_at_edge_pick.h5

# The test at three P positions
python run_dense.py --config $CFG --model edge_rp90 --batch-size 48 --out outputs/edge_rp90.h5
python run_dense.py --config $CFG --model redpan_motion --batch-size 24 --out outputs/redpan_motion.h5

# TensorFlow environment; --ceed-dir, --ross-json, --ross-h5 and --ditingmotion-h5 replace --config
python run_short.py --config $CFG --model ross --out outputs/ross.h5
python run_short.py --config $CFG --model ditingmotion --out outputs/ditingmotion.h5
python run_short.py --config $CFG --model ross --p-from-cache outputs/edge_rp90.h5 \
  --out outputs/ross_at_edge_pick.h5
python run_short.py --config $CFG --model ditingmotion --p-from-cache outputs/edge_rp90.h5 \
  --out outputs/ditingmotion_at_edge_pick.h5

CACHES="--edge outputs/edge_rp90.h5 --rpm outputs/redpan_motion.h5
  --ross outputs/ross.h5 --ditingmotion outputs/ditingmotion.h5"
AT_PICK="--dense outputs/edge_rp90.h5
  --short outputs/ross_at_edge_pick.h5 outputs/ditingmotion_at_edge_pick.h5"
SUBSET="not (region == 'nc' and year < 2023)"
python score.py $CACHES --out-dir results
python score.py $CACHES --query "$SUBSET" --out-dir results/subset
python score_at_pick.py $AT_PICK --out-dir results/at_edge_pick
python score_at_pick.py $AT_PICK --query "$SUBSET" --out-dir results/at_edge_pick_subset
python plot.py

python audit.py --full --out results/audit_report.json
python audit_scores.py --out results/score_audit_report.json
python verify_redpan_preprocessing.py --config $CFG --model edge_rp90
python verify_redpan_preprocessing.py --config $CFG --model redpan_motion
```

A dense model of `rpm_bench.extra` runs with
`python run_dense.py --config $CFG --model KEY --out outputs/KEY.h5`,
and its cache is scored with `--extra-dense outputs/KEY.h5` added to the
`score.py` commands.

Do not repeat inference when only thresholds change. Run `score.py` on the
saved predictions instead.
