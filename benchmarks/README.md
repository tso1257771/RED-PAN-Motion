# Benchmark harness for the RED-PAN-Motion manuscript

This folder holds the code that produces the evaluation numbers of the manuscript from the 90 s
HDF5 archives and the other test sets listed under [Data](#data). Table numbers in this file are
those of the manuscript of December 2026:

| Manuscript | Contents | Code |
|---|---|---|
| Table II | detection and picking, every model on six earthquake datasets | `run_native.py`, `score_table3.py` |
| Table II, AMBER column | the same models on downhole microseismic records | `run_native.py --dataset amber`, `score_amber.py` |
| Fig. 3 | joint recall against S-P time | `score_fig3.py`, `plot_fig3.py` |
| Table III | first-motion polarity with the P arrival moved in the input window, and at the P pick | `polarity_position/run_moved.py`, `polarity_position/score_moved.py` |
| Table IV, upper part | latency and memory on the Jetson Nano | `scripts/benchmarks/device/` of the repository |
| Table IV, lower part | streaming replay | `run_streaming.py`, `score_streaming.py` |

The names of the programs keep the numbers of the version of October 2026, in which Table II was the
static test of the RED-PAN models on eight test sets, Table III the comparison of all models (now
Table II), Table IV the polarity test (now Table III), Table V the device measurements and Table VI
the streaming replay (both now Table IV). So `score_table3.py` scores Table II.

The defaults follow the revised protocol ([Revision protocol](#revision-protocol)), with two
exceptions that Table II and Fig. 3 need on the command line: `--edges line` for the runs and
`--rose-noise test` for the scorers. The options that reproduce the first submission are listed under
[First submission](#reproducing-the-first-submission); with them, every scorer reproduced the
published values exactly on the archived outputs, and every runner was checked against the archived
per-record outputs ([Verification](#verification)).

## Setup

```bash
pip install -e ..                       # the redpan_motion package (repository root)
pip install -r requirements.txt         # pinned versions (Python 3.10-3.12)
cp config.example.yaml config.yaml      # then edit the data locations
export RPM_BENCH_CONFIG=$PWD/config.yaml
python -m pytest -q tests/              # synthetic data only, about 1 min
```

Run every command from `benchmarks/`: the entry points import `rpm_bench` from there (no
`PYTHONPATH` is needed once the package is installed), and relative locations resolve against the
current directory.

Locations come from one place: the defaults in `rpm_bench/config.py` (data under `../data`, outputs
under `./results`, both relative to the current directory), overridden by a YAML file (`--config` on
any entry point, or `RPM_BENCH_CONFIG`) and then by environment variables `RPM_BENCH_<KEY>` (for
example `RPM_BENCH_H5_ROOT=/data/h5`). Unknown YAML keys are reported as a warning; a missing config
file, a `{key}` reference to an unknown key, or a reference cycle is an error. Every entry point has
`--help`. A runner that reads no records (a wrong location) exits with an error instead of writing an
empty output.

**Environments.** `requirements.txt` pins the versions the published numbers were produced and
re-verified with; the pins install on Python 3.10-3.12 only (numpy 1.26.4 has no wheels for later
versions). The INT8 check is documented with torch 2.5.1, onnx 1.21.0 and onnxruntime 1.24.2, as
pinned. The one-off conversion of the RED-PAN 2022 model ([below](#red-pan-2022-model)) ran in a
separate environment, TensorFlow 2.15.1 with PyTorch 2.10; only the converted checkpoint (md5 given
there) enters the benchmark. The synthetic tests also pass with Python 3.14, numpy 2.5 and pandas
3.0, but the published values were checked only with the pins.

Model keys: `edge` (Edge-RED-PAN-Motion, shipped checkpoint `edge_rp90`), `rpm` (RED-PAN-Motion,
shipped `redpan_motion`), `redpan` (RED-PAN, the 2022 paper model; see
[RED-PAN 2022 model](#red-pan-2022-model)), `redpan_240107` (shipped `redpan_60s`, used only for the
package's S-P table). Baselines: `phasenet_stead`, `phasenet_instance`, `eqt_stead` and
`eqt_instance`.

## Models run elsewhere

The scorers read every model from its per-record result files, so a model that another program
runs is scored with the same rules. Write its rows to `<results_root>/native/<key>/<dataset>.csv`
with the columns of `run_native.py`, and declare the key in a Python module: the one named by the
environment variable `RPM_BENCH_EXTRA_MODELS` (a `.py` file or a module on the import path), or
else `extra_models.py` in this folder when it exists (ignored by git). `rpm_bench/extra.py` lists
what the module may define: the keys added to the default model lists of `score_table3.py` and
`score_fig3.py`, their display names, location defaults for the configuration, and dense
polarity models for `polarity_position/`. Without such a module, every default is the set of
models run here. The
PhaseNet+ rows of the manuscript (Table II, Fig. 3 and Table III) come from runners that are not
part of this repository. They use the authors' EQNet code and released weights.

## Revision protocol

Changes from the first submission. All of them are defaults except `--edges line` and
`--rose-noise test`:

- **One protocol for Table II and Fig. 3.** Every model, the RED-PAN models included, reads each
  whole record in windows of its own length that slide with the scheme of its release
  (`run_native.py`, `rpm_bench/native.py`): the SeisBench baselines with the `annotate` arguments
  of their weights (PhaseNet: windows of 3001 samples every 1501, 250 samples blinded at each
  window end, overlaps averaged; EQTransformer: 6000 every 3000, 500 blinded, overlaps by their
  maximum), the RED-PAN models with the release predictor's sliding mode (windows every 10 s,
  Gaussian position weights, no noise padding). The last window is aligned to the record end. A
  window end is blinded where another window covers it; at the two ends of a record none does, so
  they keep the unblinded prediction of the window that reads them, as the SeisBench benchmark
  scores a record of the window length (`annotate` returns nothing there; a 60 s STEAD record is
  one EQTransformer window, and 17% of the held-out P arrivals lie in its first 5 s).
  Every model sees the same samples
  of each record, and the scorers keep only the records that every scored model read. The first
  submission scored the RED-PAN models from one window with the labeled P at 10%, and the revision
  runs before 2026-10-30 slid every model at a 50% overlap with a plain average and no blinding,
  which understates a model whose label lies at a window edge of that grid (most RoSE P labels, at
  30.0 s).
- **Record ends before the filter (`--edges line`).** Each end of a record is extended by 2.5% of
  its length. The extension rises as a half cosine from zero to the level of the record end, which
  is the value there of a straight line fitted to the first or last second, and it is removed after
  the filter, so no recorded sample is tapered. A record shorter than the window of a model is
  followed by the median of each component of the filtered record. Table II and Fig. 3 use this
  option for every model and dataset. The default, `--edges taper`, is the 5% Tukey taper on the
  record itself, with zeros after a short record, of the runs of October 2026.
- **Record ends not searched.** Picks and detections are not searched within 2 s of a record's start
  or end (`EDGE_SEC`, `--edge-sec`), for every model. Many released STEAD records fade in over about
  the first second, and PhaseNet and EQTransformer with the INSTANCE weights pick this rise as a P
  arrival in most of the noise records that have it. The 5% taper makes the same rise in every
  record. Without the fade neither gives such a peak at the record start. The released GeoNet noise
  records are tapered too (`restore_taper`). The 2 s hold some labeled arrivals: S arrivals of CREW
  and TW near the record end, and the P arrival of six of the scored STEAD records (1.17 to 1.94 s).
  The rows keep the values of a search over the whole record (`P_pick_prob_all`, `S_pick_prob_all`,
  `mask_peak_all`), and `score_table3.py` reports the noise false positives of that search as
  `fp_whole_record`.
- **Every record.** PhaseNet-S and EQT-S run on all STEAD and TW earthquakes (no `--max-eq 30000`).
- **Test records in training (`--exclude`).** The 90 s archive builder splits each category with
  its own hash salt, so a TW or STEAD singleEQ test event can be in the train or val split of the
  Ponly or MOSAIC archives the 90 s models trained on. The benchmark PC's lists (`overlap/`,
  2026-10-29) name them: `<dataset>_test_exclude.csv`, every test record whose event is in the
  training or validation data (121,855 of the 245,741 TW and 3,464 of the 16,301 STEAD
  earthquakes; none of INSTANCE, GeoNet, CREW or the noise pools), `<dataset>_test_shared_recordings.csv`,
  only the records whose own recording is, and `ceed_polarity_test_exclude.csv`, 6,868 of the
  38,226 CEED polarity records, or 18,353 counting the CEED_SC MOSAIC windows (flag
  `via_ceed_sc_mosaic_only`), which the loader's row whitelist drops, so they were not in
  training. The `polarity` column of the CEED_NC and CEED_SC MOSAIC metadata is empty in every
  row (`input_h5_90sec_v3`, read on the PC 2026-11-01), and the loader gives an unlabeled row a
  zero polarity loss window, so the mosaic windows trained the picker and detector but not the
  polarity output. The manuscript therefore scores polarity on all 38,226 records and the list is
  kept for reference. `score_table3.py`, `score_fig3.py`, `score_table5.py`, `polarity_position/score.py`
  and `score_at_pick.py` take `--exclude LIST...` (files, or a directory for its
  `*_test_exclude.csv`; `rpm_bench.results.read_exclusions`) and drop the listed records from every
  model before the common-record intersection and the bootstrap, reporting the counts;
  `--via-ceed-sc-mosaic keep` leaves the flagged CEED records in.
- **RoSE test traces.** The RoSE column reads the test split of RoSE version 8 (`rose_root`,
  `--dataset rose`): the whole earthquake traces with both a P and an S label and finite samples
  (45–178 s). The loader skips every trace with a non-finite sample and logs the count. The first
  submission scored 15,178 ROMPLUS windows of 90 s that the archive
  builder cut from the same test split (2,894 events; `--dataset romplus`); the
  `--protocol static` scorers keep them. Part of the RoSE phase labels are picks of the RED-PAN
  60 s release of 2024, so Table II and Fig. 3 score only the traces whose P and S labels are both
  analyst picks (`score_table3.py` and `score_fig3.py --rose-labels manual`). Records that the
  release flags for a faulty component are left out with `--exclude`; their list is not in this
  repository while the access to RoSE is restricted. The RoSE column was run on version 8
  (10.5281/zenodo.24958794) and not again on version 9 (10.5281/zenodo.25269923), which has the same
  test records and samples. Version 9 changed the chunks and `trace_name`: match records between the
  versions by `trace_name_original`.
- **RoSE test noise (`--dataset rose_noise_test`, `--rose-noise test`).** The RoSE false positives
  are counted on the noise windows of the RoSE test split, each cut to its middle 60 s. The windows
  were kept only where four pickers, the RED-PAN 60 s release of 2024 and PhaseNet+ among them, found
  no arrival, so they are not an unselected sample. Without the option the RoSE column has no noise.
- **Channel order of the SeisBench baselines.** PhaseNet and EQTransformer read the channels in the
  order of their weights (`component_order` Z, N, E for the STEAD and INSTANCE weights). The first
  submission passed them the records' E, N, Z order, so the input slot trained on the vertical
  component read the east component (`run_native.py --legacy-channel-order` reproduces it).
- **Rates and intervals.** The scorers report recall, false positives per hour of noise and, by
  default, bootstrap 95% intervals (`rpm_bench/stats.py`): earthquake records are resampled by
  event, noise records one by one, with the same draws for every model, so the interval of a
  difference between two models is paired. `build_event_maps.py` writes the events of the STEAD,
  GeoNet and CREW records, whose names do not contain the event.
- **Pooled noise preprocessing.** `run_noise.py` demeans, tapers, filters and z-scores each noise
  record as `run_static.py` does its earthquake records (`--preprocess static`). The first
  submission filtered without demean or taper, which leaves filter transients at the record ends
  and lowers the model's sensitivity elsewhere in the record. `score_table2.py` also reports the
  false positives per hour of the recorded noise alone (`real_noise`): the 90 s models read each
  60 s STEAD test-noise trace after 30 s of spectrum-matched padding, which the hours of
  `noise_hours` include.
- **Repeatable runs.** `run_native.py --seed` (default 0) seeds the fill of the GeoNet holdout's
  tapered noise edges; `run_static.py --seed 0` seeds the window padding.
- **Streaming replay.** `score_streaming.py` also reports every model on the same noise span
  (windows ending at least 90 s after the record start), at one fixed operating point, and with
  predictions updated only as often as one Jetson core allows, with the computation latency added
  to the delay. At these points a detected record is scored at its earliest report, the first
  window that satisfies the thresholds; the first submission took the window with the smallest
  delay, which can be a later window when the pick moves. The revision outputs also give the
  report time after the catalog P (`report_after_p`), the false triggers with the picks of one
  record within 0.5 s of each other counted once (`fp_merged`), and the fire-ASAP search with mask
  thresholds up to 0.99 (`asap_wide_grid`), since the best F1 lies at the grid's largest mask
  threshold, 0.8. The first submission's grid outputs are kept unchanged. Table IV is the `cadence`
  row of `asap_once`: each false trigger counts once, in the threshold search and in the scores.
- **Limit of a hit.** A pick exactly at the tolerance (0.5 s for P, 1.0 s for S) is a hit
  (`rpm_bench.picks.within`). Before December 17, 2026 rounding could make it a miss.
- **Polarity with the P arrival moved in the window** (Table III, `polarity_position/run_moved.py` and
  `score_moved.py`): the window is cut with the catalog P 0 to 0.5 s before or after its reference
  position. A model with a picker is read at its own P pick, and P pick and polarity each need a
  probability of at least 0.3. Ross et al. and DiTingMotion have no picker, so only their polarity
  counts. The last three columns are precision, recall and F1 at the P pick.
- **Polarity at three P positions** (not in the manuscript, `polarity_position/`): the score of every model on
  a subset of the records (`score.py --query`, for example without the Northern California records
  from before 2023), and Ross et al. and
  DiTingMotion read at Edge-RED-PAN-Motion's own P picks (`run_short.py --p-from-cache`,
  `score_at_pick.py`).

## Commands per table and figure

`M` = each of `edge rpm redpan`; `B` = each of `phasenet_stead phasenet_instance eqt_stead
eqt_instance`. Runners write to `results/` (layout below); scorers read from it. The STEAD
earthquakes of Table II are the 16,301 test.npy records outside the 90 s training and validation
splits, from 13,964 events; write their trace names (not event ids, despite the file name) once with

```bash
python -c "from rpm_bench import config, results as r; c = config.load(); \
open('stead_heldout_evids.txt', 'w').write('\n'.join(sorted(r.stead_heldout(c)[0])))"
```

| Output | Runs (once per model / dataset) | Scorer |
|---|---|---|
| **Table II** (six datasets, threshold 0.3, joint F1 and P and S pick F1) | `run_native.py --model X --dataset D --edges line` for X in `M` and `B`, for D in `stead geonet geonet_noise_test crew tw instance rose rose_noise_test` (`--evids stead_heldout_evids.txt` for `stead`) | `build_event_maps.py`, then `score_table3.py --pick-f1 --rose-labels manual --rose-noise test --exclude LIST` (LIST: the RoSE records left out, see above; add `overlap/` for the values without the test records in training) |
| **Table II**, AMBER column (and the comparison at 1 kHz) | `run_native.py --model X --dataset amber --edges line` for X in `M` and `B` (`--dataset amber_1khz` for 1 kHz) | `score_amber.py` (`--datasets amber amber_1khz`) |
| **Fig. 3** (`f1_vs_sp_time.csv`) | the Table II runs, plus `run_native.py --model X --dataset rocknet_noise_test --edges line` (the pooled noise is the noise of the Table II runs and the RockNet test noise) | `score_fig3.py --rose-labels manual --rose-noise test --exclude LIST`, then `plot_fig3.py` |
| **Table III** (polarity with the P arrival moved in the window, and at the P pick) | `polarity_position/`: `run_moved.py --model X` for `edge_rp90`, `redpan_motion`, `ross` and `ditingmotion`; for the last three columns of the classifiers `run_dense.py --model edge_rp90` and `run_short.py --p-from-cache` | `polarity_position/score_moved.py`; see `polarity_position/README.md` |
| Polarity at three P positions (not in the manuscript of December 2026) | `polarity_position/`: `run_dense.py` (Edge-RED-PAN-Motion, RED-PAN-Motion) and `run_short.py` (Ross et al., DiTingMotion; also with `--p-from-cache`) | `polarity_position/score.py`, `score_at_pick.py` (`--exclude overlap/ceed_polarity_test_exclude.csv`); see `polarity_position/README.md` |
| **Table IV**, latency and memory | `scripts/benchmarks/device/` of the repository (`README.md` there) | — |
| **Table IV**, streaming replay | `run_streaming.py --model M --mode eq` and `--mode noise` (`run_streaming_shard.py` splits a replay over several processes); `--model redpan --mode noise --noise-mask mask` for the RED-PAN noise replay with the mask | `score_streaming.py` (`--noise-subdir noise_mask` for the mask replay); `check_streaming_windows.py` counts short 60 s windows |
| Static test of the RED-PAN models on eight test sets, and the detector-trigger count (not in the manuscript of December 2026) | `run_static.py --model M --dataset D --seed 0` for D in `ceed_nc ceed_sc crew geonet instance romplus stead_h5 tw` (GeoNet: the 2013–2014 holdout earthquakes); `run_noise.py --model M --pool P` for P in `STEAD_test GeoNet_test INSTANCE_test RockNet_test TW_test` | `build_event_maps.py`, then `score_table2.py` |
| Trigger duration against S-P time (not in the manuscript of December 2026) | the static runs of `edge` | `score_duration.py` |
| **INT8 check** | — | `int8_pick_f1.py --calib minmax` / `--calib percentile`, or `--int8-onnx GRAPH` to score an existing INT8 graph |
| Package S-P threshold tables (`redpan_motion/sp_thresholds.py`; not a manuscript table) | the static runs | `score_table4.py` (add `--models ... redpan_240107` for the package table) |
| CEED polarity at the catalog P (Table V of the first submission) | `run_polarity.py --model edge` and `--model rpm` | `score_table5.py` (`--exclude` as for Table III) |
| STEAD test-noise archive (input) | `build_stead_noise_test.py` | — |
| GeoNet 2013–2014 holdout (input) | `build_geonet_holdout.py --kind events` and `--kind noise` | — |
| 90 s HDF5 archives (input) | `python -m builder --dataset D --category C` (`python -m builder --list` prints the plan; see `builder/README.md`) | — |

Large splits can be run in parallel chunks: `run_static.py ... --rows 0:144500 --out chunk0.csv` (and
so on) writes one chunk. `--rows` slices only the earthquake split; the noise records are read whole
by every chunk, so pass `--no-noise` to all chunks but one. Combine the chunks with pandas
(`pd.concat([pd.read_csv(f) for f in chunks]).to_csv(out, index=False)`), not `cat`, which repeats
the header line.

### Reproducing the first submission

The table numbers here and under [Verification](#verification) are those of the first submission.

| Output | Options |
|---|---|
| Table II | `run_noise.py --preprocess legacy`; `score_table2.py --n-boot 0` |
| Table III | the RED-PAN models from `run_static.py --model M --dataset D --picks` for D in `stead geonet crew tw instance romplus stead_noise_test` and `run_static_noise.py --model M --pool GeoNet --picks`; the baselines from `run_native.py ... --edge-sec 0 --legacy-channel-order`, with `--max-eq 30000` for `phasenet_stead` and `eqt_stead` on `stead` and `tw`; `score_table3.py --protocol static --n-boot 0` (`--geonet-noise holdout` for the GeoNet noise of the first version; `score_table3_geonet_test_noise.py` prints both) |
| Fig. 3 | the Table II noise runs with `--preprocess legacy` and the static runs above; `score_fig3.py --protocol static --edges 0 5 10 15 20 25 30 inf --n-boot 0`; `plot_fig3.py --metric F1_fit` |
| Table VI | the `best` and `asap` entries of `score_streaming.py` |

### Results layout

```
results/static/<model>/<dataset>.csv             one row per (record, mask trigger)
results/noise/<model>/noisefp[_triggers]_<POOL>.csv
results/native/<model>/<dataset>.csv             every model, one row per record (Table II, Fig. 3)
results/events/{stead,geonet,crew}.csv           record -> event (build_event_maps.py)
results/polarity/<model>_polarity_per_event.csv
results/streaming/<model>/{eq,noise}/*.csv       tab-separated, one file per event / noise record
results/streaming/<model>/noise_mask/*.csv       60 s models, --noise-mask mask (score_streaming.py --noise-subdir noise_mask)
results/int8/<tag>/                              graphs, per-record picks, scores
results/f1_vs_sp_time.csv, fig3_f1_sp.{pdf,png}  score_fig3.py, plot_fig3.py
polarity_position/outputs/*.h5                   polarity_position/ caches (gitignored; about 23 GB per dense model)
```

`run_streaming.py` writes each event file atomically (`<EVID>.csv.tmp`, then renamed), so a stopped
run can be restarted and skips the finished events.

## Data

| Config key | Contents | Used by | Source |
|---|---|---|---|
| `h5_root` | 90 s HDF5 archives, one directory per dataset: `<DS>/<DS>_dataset_90s_singleEQ.h5` and `..._noise.h5`, each with groups `/<category>/<split>/waveforms` (N, 3, 9000) float32, raw counts, E/N/Z, and a sidecar `..._metadata.csv` (`hdf5_index, sample_id, category, split, p_arrival_sample, s_arrival_sample, ...`). Directories: `CEED_NC CEED_SC CREW GeoNet INSTANCE ROMPLUS RockNet STEAD TW` | static runs, noise runs, INT8 | built from TW (restricted, Central Weather Administration), CEED (SeisBench), CREW (SeisBench), GeoNet, INSTANCE, ROMPLUS (RoSE), RockNet and STEAD with the archive builder in `builder/` (`python -m builder`; see `builder/README.md`) |
| `stead_noise_test_dir` | `STEAD_dataset_90s_noise_test.h5` (+ metadata), the 23,526 official STEAD test noise records as 90 s windows (md5 `0af03c69c2bde5159e980397dc01705d`) | `STEAD_test` pool, `stead_noise_test` | `build_stead_noise_test.py` from `stead_root` |
| `stead_root` | original STEAD release `merge.hdf5`, `merge.csv`, and the test trace list `test.npy` (126,566 names: 103,040 earthquakes, 23,526 noise; md5 `debefda348742abad1ce72f9d8541838`) | Table II, Fig. 3, noise builder | STEAD (Mousavi et al., 2019) |
| `geonet_holdout_root` | GeoNet 2013–2014 holdout: `metadata.csv` + `waveforms/<trace>.npy` (70,583 earthquakes, 270 s, P at 90 s) and `metadata_noise.csv` + `noise_waveforms/` (22,479 noise records, 120 s) | Table II, Fig. 3, static runs | `build_geonet_holdout.py` from `geonet_source_root` (the GeoNet benchmark dataset: `event_dataset/{metadata,waveform_data}`, `noise_dataset/{metadata,waveform_data}`) |
| `rose_root` | released RoSE files in SeisBench format: `chunks`, `metadata<chunk>.csv`, `waveforms<chunk>.hdf5` (Z, N, E, raw counts, 100 Hz); the earthquake chunks (`--dataset rose`) and the `noise<year>` chunks (`--dataset rose_noise_test`) | Table II, Fig. 3 | RoSE version 8 (Zenodo, restricted access) |
| `amber_root` | AMBER release: `metadata.csv`, `waveforms.hdf5` (N, E, Z, 2 kHz). The test split is the one of the release; the earthquake records scored are those on which every event has a P pick and a later S pick within the record | Table II, AMBER column | AMBER (Zenodo, 10.5281/zenodo.18944111) |
| `ceed_cache`, `ceed_test_ids` | SeisBench CEED cache (`metadata*.csv`, `waveforms<region><year>.hdf5`) and `ceed_test_ids_100k.npy` (99,998 NC + SC traces, 2021–2023; md5 `f96aef3fe2e28dc7e5f3b31bf2d196db`, 14 MB, distributed with the release, not in git) | `run_polarity.py`, `polarity_position/` (Table III) | CEED (SeisBench) |
| `eew_root` | `EQ_Mw4_to_6.9/<network>_<evid>/*.sac` (437 events) and `noise/sac_120s_{CWB_StrongMotion,Palert}/<id>/*.sac` (4,370 records of 120 s) | streaming replay | Taiwan strong-motion and P-alert records (restricted) |
| `redpan_paper_ckpt` | the RED-PAN 2022 paper model in PyTorch | `--model redpan` | [RED-PAN 2022 model](#red-pan-2022-model) |
| `ross_json`, `ross_h5`, `ditingmotion_h5` | released weights of the Ross et al. (2018) first-motion CNN (SCEDC) and of DiTingMotion (`DiTingMotionJul.hdf5`) | `polarity_position/run_short.py` | the authors' releases; SHA-256 in `polarity_position/README.md` |
| `crew_root` (builder key) | SeisBench CREW download (`metadata<chunk>.csv`) | `build_event_maps.py` | CREW (SeisBench) |

Small lists shipped here: `data/eew_matched800_noise.txt` (the 800 noise records the original 60 s
RED-PAN replay was run on; `score_streaming.py` also reports scores on this subset) and `data/int8/`
(INT8 calibration and evaluation records).

## RED-PAN 2022 model

RED-PAN is evaluated with the model of the original paper (Liao et al., 2022), commit `93753bd` of
https://github.com/tso1257771/RED-PAN ("trained models described in original paper"), not with the
`REDPAN_60s_240107` release shipped in the package. Convert it once (TensorFlow is needed only here):

```bash
git clone https://github.com/tso1257771/RED-PAN && cd RED-PAN
git archive 93753bd pretrained_model/REDPAN_60s | tar -x -C /tmp/redpan_paper
git archive 2355054^ REDPAN_tools | tar -x -C /tmp/redpan_tools     # the TF model code of that era
cd <RED-PAN-Motion>
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/convert_redpan_60s.py \
    --tf-dir /tmp/redpan_paper/pretrained_model/REDPAN_60s --tf-tools /tmp/redpan_tools \
    --out <data_root>/checkpoints/redpan_60s_paper --verify
```

Expected: TF `train.hdf5` sha256 `0718a299d1ffcbed9632cbe5c46e86d806409c843bd5f6ac236964e60ca729d3`,
349,685 trainable parameters, picker / detector parity about 2e-7, and `best.pt` md5
`cc99ae8ff1e9142c0cefd1a21f66ab33` (TensorFlow 2.15.1, PyTorch 2.10).

## Runtimes

Measured on one RTX 2080 Ti with a Xeon W-2125 (8 threads); the runners are CPU-bound by
preprocessing, so several processes in parallel share one GPU well.

| Step | Approximate time |
|---|---|
| `run_static.py`, one model | 30–40 records/s per process: CREW 25 min, INSTANCE 20 min, GeoNet holdout 1 h, STEAD test 1.2 h, TW 3–4 h, CEED-SC (578k) 5 h (or 1.5 h in four `--rows` chunks) |
| `run_noise.py`, all five pools, one model | 15–25 min |
| `run_native.py`, one baseline, one dataset | 25 records/s (CREW 30 min, TW 3 h) |
| `run_polarity.py`, one model | about 25 min for 99,998 records |
| `run_streaming.py`, one model | earthquakes 45 min; noise 2.2 h (90 s models), 4.4 h (60 s RED-PAN) |
| `int8_pick_f1.py`, one variant | 3 min |
| scorers | 1–15 min each (`score_table4.py` and Fig. 3 are the slowest) |
| `tests/` (synthetic) | about 1 min |

## Verification

The revision defaults were checked on the synthetic tests (`tests/`) and on 400 held-out STEAD
earthquakes and 400 STEAD test noise records on a second PC; the full revision runs are listed under
[Commands per table and figure](#commands-per-table-and-figure). The checks below were run on the
benchmark PC before the revision, with the first-submission options:

- **Scorers on the archived outputs** reproduce the published values exactly: Table II (24 cells with
  GeoNet on the 2013–2014 holdout, macros, n, joint FP, detector-trigger counts), Table III (42 cells,
  CREW recall), the S-P threshold table of the first submission (its Table IV) and the four package
  S-P tables (`edge_rp90`, `redpan_motion`, `redpan_60s` for the paper model and for 240107),
  Fig. 3 (35 rows: F1, recall, n, thresholds), Section II-E (trigger count, correlations, bin
  medians), the CEED polarity table of the first submission (its Table V; 16 cells, McNemar counts
  and p), the streaming replay (best F1 and fire-ASAP delays on the full noise and on the 800
  subset) and the INT8 check (all variants of the results note).
- **Runners vs the archived per-record outputs:** on every record whose window needs no random
  padding, `run_static.py` and `run_noise.py` are bit-identical, or within 6e-7 (float32 rounding on
  GPU or CPU), with identical rows, triggers and picks (all three models), and `run_native.py` is
  bit-identical (PhaseNet, EQTransformer); `run_polarity.py` is bit-identical to the original script (both models, on a
  synthetic CEED cache, since the CEED cache was not on that PC); `run_streaming.py` matches the
  archived replay files (delays exact, probabilities to 4e-7); `build_stead_noise_test.py` reproduces
  the published file to 3e-5 counts. The packaged models load the shipped checkpoints, whose weights
  are identical tensor by tensor to the ones benchmarked.
- **Not bit-reproducible by design:** windows that extend past a record are filled with
  spectrum-matched noise from an unseeded generator (as in the manuscript runs), so a re-run differs
  slightly on those records; scores agree to the reported precision. `--seed` (`run_static.py`,
  `build_geonet_holdout.py`) makes a re-run repeatable, but it does not reproduce the archived
  padding.
- **GeoNet-holdout noise records:** `iter_geonet_noise` (`restore_taper`) replaces the tapered record
  edges with spectrum-matched noise from numpy's global generator, which `run_native.py` seeds
  (`--seed`, default 0). A run that reads the whole 120 s record without the seed differs between
  re-runs on those records. The 90 s static crop leaves the edges out.
- **AMBER runs:** `run_native.py --edges line` and `score_amber.py` were run on a fresh download of
  the release for the seven models of this repository, at 2 and 1 kHz. Joint, P and S F1, the joint
  hits, the false positives and the pick errors equal the values saved for the manuscript. Set
  `NVIDIA_TF32_OVERRIDE=0` for this. Without it, PyTorch uses reduced precision (TF32) in the
  convolutions on recent NVIDIA GPUs, and a few picks near the threshold or the tolerance change.
- **Re-verified after the code cleanup (cce69a9):** every scorer's output is byte-identical to the
  pre-cleanup code (9314d78) on the archived outputs, and the runners are bit-identical between the
  two versions.

## Known caveats (kept so that the published values reproduce)

- **Streaming replay, 60 s RED-PAN noise:** the original noise replay stored the P probability in the
  `Mask_probability` column (the mask was computed but not written), so RED-PAN's noise false alarms
  are gated on P probability where the other models are gated on the mask. `run_streaming.py` keeps
  this by default (`--noise-mask legacy`); `--noise-mask mask` writes the mask, and the scores gated on
  the mask differ from the published ones. The 90 s replays always stored the mask.
- **GeoNet holdout noise:** the 22,479 noise records come from a seeded split of the GeoNet
  noise that is independent of the 90 s archive's split; 13,752 of them are in the archive's training
  split and 4,423 in its validation split. The holdout earthquakes are not in the archive. Table II
  and Fig. 3 use the GeoNet test noise instead (16,384 records, all from 2024), as `score_table3.py`
  does by default; `score_table3_geonet_test_noise.py` prints the scores on both for the first
  submission.
- **Pick F1 (Table II, `--pick-f1`):** every model's scored pick follows the native SeisBench rule
  (`rpm_bench/picks.py`): the highest `find_peaks` peak within the tolerance around the label, or the
  highest peak of the record on noise. The first submission's P / S F1 used the pick of the
  highest-mean trigger row instead, which for the RED-PAN models is the argmax inside that mask
  trigger; a RED-PAN noise record without a trigger could not be a false positive. For the
  baselines the two rules agree.
- **Static windows** place the labeled P at 10% of the model window (an evaluation convenience that uses
  the label, the same for all RED-PAN models).
- **INT8:** the accuracy change depends on the calibration method (MinMax or Percentile on real records,
  or the archived graph calibrated on synthetic windows); name it when citing.
- **Trigger end sample:** obspy's `trigger_onset` returns the last active sample as the trigger end
  (inclusive). `extract_triggers` (static runs and the noise trigger rows), the trigger statistics
  of `run_polarity.py` and the peak-in-trigger test of the streaming replay use `[lo:hi]` or
  `lo <= i < hi`, which leave that sample out, while the per-record detector-trigger maximum of
  `run_noise.py` uses `[lo:hi + 1]`. The effect is at most one sample per trigger.
- **60 s replay padding (vendored RED-PAN code):** `sac_len_complement` appends `len(data)` zeros per
  missing sample, so a trace k samples short grows to 2^k times its length (the zeros lie after the
  record end; a warning is logged when k > 1). `stream_standardize` pads a short window with zeros
  inserted before its last sample, so a window that starts before the record start keeps its data at
  the window start, shifted in time; `run_streaming.py` logs how many windows of each event were short.
  In the manuscript's earthquake replay no window is short: the labeled P is 65 s into every record,
  so the earliest window starts 4 s inside it (`check_streaming_windows.py` counts them).
- **One-sample window offset (streaming replay):** each window is sliced including both ends and cut
  to its first 6,000 (60 s) or 9,000 (90 s) samples, so its newest sample is dropped. The model sees
  data up to 0.01 s before the time the delay is measured from: every delay is 0.01 s longer than the
  data used, the same for every model.
- **`polarity_at_P` column of the static CSVs:** channel 0 of the polarity output at the P pick, which
  for the 3-class [N, U, D] head of `edge` and `rpm` is P(None), not a signed polarity. No scorer
  reads it (polarity is scored from `run_polarity.py` and `polarity_position/`); the name is kept so that the CSVs match the
  archived outputs.
- **Noise-run input of the first submission:** with `--preprocess legacy`, `run_noise.py` filters
  the record without the demean and 5% Tukey taper of `run_static.py`, and z-scores with `std` where
  `std > 1e-8` (else 1) instead of `std + 1e-10`, as the first submission's noise run did. On 300
  STEAD test-noise records, Edge-RED-PAN-Motion has 2 joint false positives with the default
  preprocessing and 0 with the legacy one; both triggers lie 35 to 58 s into the record and have
  P and S above threshold.
- **Record edges:** the 2 s edge rule removes picks and detections whose peak lies in the first or
  last 2 s of a record. An arrival labeled there is found only when the pick lies in the searched
  part and within the tolerance, so most of them are missed by every model.

## Not included

Left out because no manuscript number depends on them: the sliding-window mode and its padding, the
TensorFlow RED-PAN wrapper and the TF-era noise script (the published RED-PAN rows use the PyTorch port
of the 2022 model), the earlier Table II scorer (it counted noise records as missed earthquakes) and the
step-by-step re-run decomposition, the legacy summaries and sweeps (`summarize_3way_*`, `analyze_*`,
`joint_threshold_sweep_*`), wrappers and benchmarks of other models (PhaseNO, earlier
RED-PAN-Motion versions), the CEED pick/detection and band-pass polarity variants, the moving-window
normalization path, and the on-device latency/energy scripts (already in `scripts/benchmarks/device/`).

The 90 s archives are an input here. `builder/` rebuilds them from the dataset releases
(`python -m builder`; see `builder/README.md` for each dataset, including the CEED converter). The TW
waveforms are restricted, so the TW archives cannot be rebuilt from public data.
