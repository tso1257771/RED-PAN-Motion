# RED-PAN-Motion

Multi-task seismic deep learning for **90-second** waveform windows. A single
MTAN R2U-Net performs three tasks at once:

- **Detection**: a per-sample earthquake / no-earthquake mask
- **Phase picking**: P / S / Noise probabilities
- **First-motion polarity**: Up / Down / None at the P arrival

This is the standalone, **pure-PyTorch** home of the RP90-Motion model
(checkpoint `redpan_motion`). The original TensorFlow RED-PAN is at
[tso1257771/RED-PAN](https://github.com/tso1257771/RED-PAN).

---

## Why 90 s?

The 90-second window (9000 samples at 100 Hz) covers large events whose P to S
separation the 60-second RED-PAN truncates. The depth-5 backbone keeps single
pass inference fast on long continuous traces and adds a polarity head for
first motion.

## Install

The package includes the four pretrained checkpoints, so one line installs
everything needed to run them:

```bash
pip install "redpan_motion[seisbench] @ git+https://github.com/tso1257771/RED-PAN-Motion@v0.2.0"
```

For development, from a clone, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/tso1257771/RED-PAN-Motion
cd RED-PAN-Motion
uv sync                     # .venv with Python 3.12, the locked dependencies,
                            #   pytest, ruff, seisbench and this package (editable)
uv run pytest               # run a command inside .venv
uv run python scripts/microseismic_inference.py --help
uv run --with jupyter jupyter lab   # the notebooks; the kernel sees .venv
```

`uv.lock` fixes every version, so `uv sync` builds the same environment on any
machine; `.python-version` selects Python 3.12. `uv sync --extra tf` adds
TensorFlow. Torch comes from PyPI, whose Linux wheels include CUDA.

Or with pip:

```bash
pip install -e .            # core (pure PyTorch)
pip install -e ".[dev]"     # + pytest / black / ruff
pip install -e ".[seisbench]"  # + seisbench, for redpan_motion.integrations.seisbench
pip install -e ".[tf]"      # + tensorflow, only for TF->torch weight conversion
```

Core dependencies are `torch>=2.0, numpy, scipy, pandas, obspy, h5py, tqdm`.
**No TensorFlow is imported at runtime.** The few `import tensorflow` calls are
lazy and live only inside the optional helpers that convert weights.

## Quick start

`REDPANPredictor.from_checkpoint` takes the name of a shipped checkpoint
(`redpan_60s`, `redpan_motion`, `edge_rp90` or `redpan60_microseismic`) or a
path to a `.pt` file. It
reads the `config.json` beside the weights and rebuilds the architecture the
checkpoint was trained with.

```python
import numpy as np
from redpan_motion.inference import REDPANPredictor

predictor = REDPANPredictor.from_checkpoint("redpan_motion", device="cuda")

# Sliding-window inference over a long 3-component trace (C, T) at 100 Hz.
waveform = np.random.randn(3, 60000).astype("float32")
picker, detector = predictor.predict_array(waveform)   # (T, 3) P/S/N ; (T, 2) event mask
polarity = predictor.last_polarity                     # (T, 3) N/U/D (None, Up, Down), aligned to picker (property)
```

A single 90 s window straight through the network returns the raw 3-tuple:

```python
import torch
model = predictor.model.eval()                         # MTAN_R2UNet_RP90_Motion
with torch.no_grad():
    picker, polarity, detector = model(torch.randn(1, 3, 9000))
# picker (1,3,9000) P/S/N · polarity (1,3,9000) N/U/D · detector (1,2,9000) event mask
```

> `scripts/verify_install.py` shows the explicit
> `build_mtan_r2unet_rp90_motion(**config)` construction, for use without the
> predictor.

### Through SeisBench

With the `seisbench` extra installed, the checkpoints load as SeisBench
`WaveformModel`s, so `annotate` and `classify` work on ObsPy streams as they do
for PhaseNet or EQTransformer:

```python
from redpan_motion.integrations.seisbench import RedpanSB60s, RedpanSB90s

model = RedpanSB90s.from_redpan_checkpoint("redpan_motion")  # or "edge_rp90"
# model = RedpanSB60s.from_redpan_checkpoint("redpan_60s")
picks = model.classify(stream).picks      # stream: an obspy.Stream at any sampling rate
```

SeisBench resamples every stream to 100 Hz. That is right for the three 100 Hz
models, but not for kHz records read by `redpan60_microseismic`
(see [Microseismic records](#microseismic-records)).

### Worked example

[`notebooks/fdsn_inference.ipynb`](notebooks/fdsn_inference.ipynb) downloads the
waveforms of one earthquake from FDSN services with ObsPy, runs the three
checkpoints through both interfaces, and compares the picks with iasp91 arrival
times.

## Daily picking

`scripts/daily/` picks a day archive and writes one CSV per instrument and day.

| file | role |
|---|---|
| `redpan_motion_daily.py` | the worker: one day, or one share of its instruments (`-i k -n N`) |
| `multiprocess_redpan_motion.py` | runs the worker over a range of days, `-n` processes at a time |
| `run_daily.sh` | the settings, and the command that runs the driver |

Edit the settings at the top of `run_daily.sh` (archive, output folder,
checkpoint, number of processes, GPUs, days), then run

```bash
bash scripts/daily/run_daily.sh          # yesterday (UTC) when no day is set
```

Each day is split into `n_processes` shares. Every share is a new process that
exits when it is done, so memory is returned after every day, however long the
range. A day whose instruments all have a CSV gets a `.done` marker and is
skipped the next time, so running the script again resumes an interrupted run.
Logs are in `<out>/logs/`.

The worker reads the layout
`<datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>`;
for another layout, change `list_instruments` in `redpan_motion_daily.py`. Picks
go to `<out>/<YYYY>/<JJJ>/picks_<NET>.<STA>.<LOC>.<CHN2>.csv`, with the columns
of `redpan_motion.picks.COLUMNS`. Amplitudes need one StationXML file per
station (`xml_dir`). The worker resamples every record to 100 Hz, so it runs
the three 100 Hz checkpoints; kHz records go through `redpan60_microseismic`
as in [Microseismic records](#microseismic-records).

### Wood-Anderson amplitudes with their noise, for picks that exist

`WA_amp_disp_mm` follows CWA's rule, which adds a 1-25 Hz band-pass only when
the record is quiet, and nothing about the noise is stored. For a small quake
the reading is then often the noise of the day. `scripts/daily/wa_noise_daily.py`
measures every P-S pair of existing pick CSVs again from the waveforms, with the
same fixed processing for every record, and stores the noise next to the signal.
It needs no model and no GPU, it only reads the pick CSVs, and it decides
nothing: every pair gets a row.

| file | role |
|---|---|
| `redpan_motion/wa_noise.py` | the measurement of one pair, and the list of columns with their meaning |
| `scripts/daily/wa_noise_daily.py` | one day: reads `picks_*.csv` and the waveforms, writes `wa_*.csv.gz` |
| `scripts/daily/run_wa_noise.sh` | the settings, and the loop over days |

```bash
bash scripts/daily/run_wa_noise.sh       # after editing the settings at its top
```

Output is `<out>/<YYYY>/<JJJ>/wa_<NET>.<STA>.<LOC>.<CHN2>.csv.gz`, one row per
pair, joined to the pick CSV on `id` and `pick_idx`. Per pair: the standard
Wood-Anderson instrument of IASPEI (0.8 s, damping 0.7, magnification 2080) in
seven fixed bands (no band-pass, 0.5, 0.75, 1, 2 and 4 Hz to 25 Hz, and 0.5-10 Hz;
every band has the 0.075-35 Hz filter that goes before the response removal),
and for each band and component the peak, half the largest peak-to-trough swing
and its period, the peak in a window ended before the next P pick, the root mean
square of the S window, and three noise numbers from before P. With them come the
window bounds, the time to the neighbouring P picks, the share of each window
that was not recorded, the raw count range for a clipping check, the channel,
azimuth and sensitivity used, and the processing version.

A row whose amplitudes are empty says why in `note`. A row with `gap_sig` above 0
has samples in its amplitude window that were not recorded and are interpolated:
its amplitude can be wrong (a gap of 0.5 s at the peak changed it by 30 to 40 %
in a test), so the later analysis has to choose a limit for `gap_sig`.

**How to run it on a new archive (in this order)**

1. Edit the settings at the top of `scripts/daily/run_wa_noise.sh`.
   `n_processes`: the number of free cores, and not more than the free memory in
   GB divided by 2. Leave `max_missing` and `max_trouble` at 0.05.
2. Trial. Set the dates to one day with many quakes and run it, once for a day
   of the first year, once for a middle year and once for the last year (the
   network and the digitizers changed). A day takes roughly 10 to 30 minutes
   with 16 processes. The archive must also hold the day before and the day
   after: without them the pairs within a few minutes of midnight have poor or
   empty noise numbers and amplitudes.
3. Check each trial day:

   ```bash
   PYTHONPATH=. python scripts/daily/check_wa_noise.py --picks <picks> --out <out> -y 2020 -j 100 --strict --max-no-waveform <max_missing>
   ```

   It prints one line per check with its numbers and limits, then `CHECK PASSED`
   or `CHECK FAILED` with the names of the failed checks. With `--strict` a day
   with too few clear readings to compare with `WA_amp_disp_mm` fails: take a
   day with more quakes.
   If a day did not finish because `x %` of the instruments have no waveform
   file, and the archive really lacks them (instruments picked from another
   source), set `max_missing` a little above the largest x of the trial days.
4. When the trial days pass, set the dates to the full range and run it inside
   `screen` or `tmux`. It checks every 20th finished day by itself and writes
   the result to `<out>/logs/run.log`.
5. To stop it: Ctrl-C, or `kill $(cat <out>/logs/run.pid)`. The day in work ends
   at once. Start the script again to go on: finished days and finished
   instruments are skipped. Two runs on one output folder are refused.

**What the messages mean**

| message | meaning | what to do |
|---|---|---|
| `stopped: folder not found` | a path in the settings is wrong | correct the path |
| `exit code 2` for a day | no waveform of the day was found, or no `<NET>.<STA>.xml` in `xml_dir` | check `datadir`, `layout` and `xml_dir`. The day's log names the cause |
| `... instruments with pairs have no waveform file (x %, limit 5 %)` in a day's log | part of the archive is missing for that day | if the disk is not mounted, mount it and run again. If the archive really lacks these files, raise `max_missing` above x and run again |
| `some instruments could not be read` for a day | a waveform file, a station file or a pick CSV gave an error, the measurement failed, or many pairs of an instrument had no data | nothing. The second pass tries them again. If that fails too, their rows are written (what could be measured, the rest with the reason in `note`), and `failed.txt` of the day lists them |
| `... instruments are in trouble (limit 5 %, --max-trouble): no row of them is kept` in a day's log | more than 5 % of the instruments of the day (and more than two) were in trouble | the day stays unfinished. `failed.txt` of the day names them. Check the mount and these files, then run again |
| `exit code 1` for a day | the day failed as a whole: a folder could not be listed, too many instruments lack a waveform file or are in trouble, or a worker was killed | read the day's log, it names the cause. The rows of this table tell what to do |
| `the archive could not be listed` or `the pick folder could not be listed` in a day's log | a folder gave an error | check the mount and run again |
| `a worker process was killed` in a day's log, or `out of memory` in `failed.txt` | not enough memory | lower `n_processes` (up to 2 GB each) and run again. The day ends within seconds and nothing of it is marked as finished. Rows are never written for an instrument that ran out of memory |
| `stopped after 12h` for a day (exit code 124) | the day ran longer than `day_timeout` (a mount that hangs) | check the mount and run again |
| `killed (after 12h, or by the system when memory ran out)` for a day (exit code 137) | the day did not end at the time limit, or the system killed it for memory | look at the times in `run.log`. After 12 h: check the mount. Sooner: lower `n_processes`. Then run again |
| `exit code 143` for a day | the day's process was stopped from outside (`kill`) | run again |
| `stopped: only N GB free` or `the free space ... cannot be read` | the output disk is full or gone | free space or mount it, and run again |
| `stopped: another run is using <out>` | a second copy was started | let the first one finish. If none runs and the disk does not support locks, set `lock=0` |
| `stopped by a signal` | Ctrl-C or `kill` | start the script again when ready |
| `second pass over N unfinished days` | the days that did not finish are tried once more | nothing |
| `stopped: three days in a row without waveforms` | the archive disk dropped | mount it and run again |
| `stopped: five days in a row did not finish` | a repeated fault of whole days | read the log of the last day. If it says that more than 5 % of the instruments are in trouble and the files are damaged for good, raise `max_trouble` (1 accepts any number) and run again |
| `CHECK FAILED: ['agreement']` | the new amplitude does not match `WA_amp_disp_mm` for clear readings, for a sensor code, for all together, for more than a tenth of the instruments, or a tenth of the clear readings lie far from the expected ratio | stop. The station files or the waveforms are not those the picks were made with |
| `CHECK FAILED: ['timing']` | the largest peak of near quakes (S-P below 10 s) is not near S | stop. Picks and waveforms are shifted in time |
| `CHECK FAILED: ['collapse']` | many amplitudes are far below the old ones | stop. Records are missing or replaced near the day's ends |
| `CHECK FAILED: ['measured']` | fewer than 90 % of the pairs with a waveform have an amplitude, too many pairs without waveform or station file, or more than 1 % of the pairs failed without an amplitude | check the mounts and `xml_dir`, and read `failed.txt` of the day |
| `CHECK FAILED: ['sanity']` on a single day | an unusual day (few stations, many gaps) | read the numbers. Continue if the other days pass |
| `CHECK FAILED: ['files']` or `['rows']` | an output file is missing, or the rows are not the pairs of the pick CSVs | read `failed.txt` of the day. A pick CSV or an output file that cannot be read gives `['files']`, and the line names it |
| `CHECK FAILED: ['columns']` | the output was written by another version of the code | do not mix versions in one output folder |
| `CHECK FAILED: ['components']` | the station files name or orient the channels in an unexpected way | stop and look at the station files |

A finished run prints `days still unfinished 0` and `checks failed 0`, and the
script ends with exit code 0. Any other number of unfinished days: run the
script again, it only does the unfinished days. A failed check does not stop
the run: read `<out>/logs/checks.log`. To list the instruments in trouble:
`cat <out>/*/*/failed.txt`. Every run of a day adds a block that starts with
`# run of <time>` (once the file exists). The last block of a day is the one that counts (an instrument
of an earlier block may have been measured since). After `kill -9` of the
script or a power cut, end leftover processes with `pkill -f wa_noise_daily.py`
before the next start.

Known limits. A miniSEED file that was cut inside a record is reported as
`cut short` (its size is not a whole number of records). A file cut exactly
between two records gives no sign by itself: its pairs after the cut have no
data in the window of that component, and with three such pairs (and a fifth
of the pairs) the instrument is listed in `failed.txt`. With fewer such pairs
the rows only show it in `gap_sig` and in the empty columns of the component.
If the trial days report many files as `cut short` although they are whole (an
archive that pads its files), set `max_trouble=1`: the rows are then written
in the second pass, each with the reason in `note`, and the check counts them
as kept and not as failed. Every such instrument is measured twice, so the run
takes up to twice as long. A dropout
that the archive filled with one value is found when it lasts 1 s. A shorter
one is found only when it is filled with zeros and the samples next to it lie
on one side of zero, more than four usual changes between samples away from it
(accelerometers). On an accelerometer whose level is closer to zero, a row with
`raw_min` or `raw_max` equal to 0 may hold such a dropout. A gap that the archive
filled with a ramp is not found. Where a record is coarse
(it repeats its value in more than half of the samples of the hour around) a flat stretch
that the record enters or leaves by a single step of the digitizer counts as
recorded up to 120 s and as not recorded beyond: a pair inside such a long
stretch has no noise numbers. The
first and last 0.1 to 0.5 s of a record that is not at 100 Hz are not used. A
file whose sampling rate is not a simple ratio to 100 Hz (99.99 Hz) is not
measured (`failed` with the rate in `note`). When a channel changes its rate
within a day, the longer part is used. The response is the one valid at the P
time. A pick CSV that cannot be read, also in the second pass, gives an output
file without rows and a line in `failed.txt`.

Size: about 13 MB per day of 27,000 pairs, so 70 to 150 GB for 2012 to 2026.
Time: about 0.15 to 0.2 s per pair on one core.

## Microseismic records

`redpan60_microseismic` is `redpan_60s` fine-tuned for microseismic and
very-near sources. The model counts samples, not seconds: a record at 1 or
2 kHz is read as it is, without resampling, so one 6000-sample window is 6 s at
1 kHz, and an S-P of a few tenths of a second spans tens of samples. The same
record decimated to 100 Hz loses most of these events.

```python
from redpan_motion import REDPANPredictor, bandpass_for_model, detect_events_joint
from redpan_motion.sp_thresholds import resolve_table

pred = REDPANPredictor.from_checkpoint("redpan60_microseismic", device="cuda")
x = bandpass_for_model(raw, dt=0.01, fmin=1.0, fmax=45.0)  # raw (3, T) at 1 kHz: 10-450 Hz
picker, detector = pred.predict_array(x, mode="sliding")   # 6000-sample windows, each z-scored
gate = resolve_table("redpan60_microseismic")              # (0.5, 0.6, 0.4) on every trigger
det_thr, p_thr, s_thr = gate["default"]
pairs = detect_events_joint(picker[:, 0], picker[:, 1], detector[:, 0], 0.01,
                            p_thr, s_thr, det_thr, sp_thresholds=gate)  # sample indices
```

`scripts/microseismic_inference.py` does the same for the files of one station
and writes the pairs with their times. Components go in the order horizontal,
horizontal, vertical; a one-component record, such as a DAS channel, fills all
three inputs. 100 Hz earthquake records are read as they are, in 60 s windows.

Limits:

- At 1 kHz the model does not pair a P and an S more than about 3 s apart. Read
  such records at a lower rate as well.
- It does not replace `redpan_60s` on regional earthquakes at 100 Hz: its
  detector more often breaks between P and S when S-P is 5 s or more.
- Its picker fires on noise more often than that of `redpan_60s`. Decide with
  the detector gate and time with the picker.
- On single DAS channels of surface cables, the phase of a pick is not
  reliable for very-near sources.
- It has no polarity head.

The fine-tuning code is not part of this repository. The checkpoint's
`config.json` records the training sets, splits and settings, and
[Data credits](#data-credits) lists the data.

## Pretrained checkpoints

Four checkpoints ship inside the package, in `redpan_motion/checkpoints/`,
so an install from GitHub includes them. Each directory holds the best epoch
as `best.pt` together with the `config.json` needed to rebuild its
architecture. The loaders take the directory name; a bare name always means
the shipped checkpoint, and `redpan_motion.checkpoints.checkpoint_dir(name)`
gives its path.

| checkpoint | window | heads | params | notes |
|---|---|---|---:|---|
| `redpan_60s` | 60 s / 6000 | picker, detector | ~350 k | `REDPAN_60s_240107`, the RED-PAN 60 s release of 7 January 2024. It has the architecture of Liao et al. (2022), and its training included Romanian data (RED-PAN commit `d536907`, "trained with RO data"). It is not the model evaluated in that paper, which is `pretrained_model/REDPAN_60s` of RED-PAN commit `93753bd`. Converted to PyTorch from its TensorFlow weights by `scripts/convert_redpan_60s.py`. On random input its output differs from the TensorFlow model by at most about 2e-7. It has no polarity head. |
| `redpan_motion` | 90 s / 9000 | picker, detector, polarity | ~544 k | `MTAN_R2UNet_RP90_Motion`, backbone `[8,16,24,32,40]`, trained from scratch on nine datasets: TW, CEED_NC, CEED_SC, INSTANCE, GeoNet, OBSTransformer, ROMPLUS, RockNet and STEAD. |
| `edge_rp90` | 90 s / 9000 | picker, detector, polarity | ~309 k | `EdgeRP90`, 0.205 GMAC per window, about 4.5 times fewer operations than `redpan_motion`. Trained with the same data and recipe. ONNX exports, fp32 and int8, are in `edge_model_design/deploy/`. |
| `redpan60_microseismic` | 6000 samples | picker, detector | ~350 k | `redpan_60s` fine-tuned for microseismic and very-near sources on FORGE 16B single-channel DAS, the AMBER downhole benchmark, the MiDAS manual picks of the borehole seismometers, and STEAD as rehearsal. Reads 1-2 kHz records without resampling (6 s windows at 1 kHz). `sp_thresholds.json` holds its gate. See [Microseismic records](#microseismic-records). |

Parameter counts are printed by `scripts/verify_install.py`. The tests check
the exact count of `redpan_60s` and the parameter and MAC budgets of
`edge_rp90`.

`redpan_motion/checkpoints/edge_rp90/final.pt` holds the weights of the last
training epoch as a bare state dict. The released model is `best.pt`
(epoch 189). `final.pt` is in the repository only, not in the installed
package, and nothing loads it.

## Architecture

`MTAN_R2UNet_RP90_Motion` is a depth-5 MTAN (Multi-Task Attention Network) over
a Recurrent-Residual U-Net (R2U-Net) backbone. Inference accepts any input
length `T`, which is padded to the encoder stride and cropped back.

- **Input** `(B, 3, 9000)`, the E, N and Z components, in that order, at 100 Hz. Raw Z is kept
  un-normalized for the polarity head so that the sign of first motion is
  preserved.
- **Encoder and decoder**: 5 levels, `nb_filters` per level, `strides`
  `[5,5,3,3,2]`, kernel size 7, RR-conv iterations 2, reflect padding.
- **Heads**: a shared backbone with task-attention branches for the picker
  (P/S/N), the detector (event mask), and a gated polarity stream
  (`pol_stream_width_mult`).
- **Multi-task training**: Dynamic Weight Averaging (DWA) balances the picker,
  detector and polarity losses. Mixed precision (AMP) is supported.

## Project layout

```
RED-PAN-Motion/
├── redpan_motion/               # the package
│   ├── models/             # mtan_r2unet (base blocks), mtan_r2unet_rp90_motion,
│   │                       #   edge_rp90, redpan_60s
│   ├── inference/          # predictor.py, REDPANPredictor (single/sliding, to_stream)
│   ├── picks.py            # the redpan_picks DataFrame from model output
│   ├── pairing.py          # mask-detection P-S pairing
│   ├── sp_thresholds.py    # detection thresholds that vary with S-P time
│   ├── signal.py           # the model-input filters: highpass, bandpass
│   ├── waveform_io.py      # SAC and StationXML reading, grouping of a day archive by instrument
│   ├── checkpoints/        # the released weights: redpan_60s, redpan_motion, edge_rp90,
│   │                       #   redpan60_microseismic
│   ├── integrations/       # seisbench.py: the checkpoints as SeisBench models
│   ├── amplitudes.py       # from RED-PAN: amplitudes, Wood-Anderson, SNR
│   ├── response.py         # from RED-PAN: sensor and response constants
│   ├── training/           # REDPANTrainer, losses (DWA)
│   ├── data/               # dataset.py (MultiDatasetH5), augmentation
│   └── utils/              # waveform padding, optimization, weight conversion
├── scripts/                # daily_inference, picks_to_csv, template_inference,
│   │                       #   microseismic_inference, train_rp90_motion,
│   │                       #   verify_install, convert_redpan_60s
│   ├── daily/              #   daily picking: worker, multiprocess driver, run_daily.sh
│   └── benchmarks/         #   benchmark_stead, benchmark_ceed_polarity,
│       │                   #   benchmark_polarity_filt, benchmark_p_pick_timing
│       └── device/         #   on-device latency, energy and INT8 (Jetson Nano)
├── benchmarks/             # the evaluation harness: archive builder, runners and
│                           #   scorers for the paper's tables (benchmarks/README.md)
├── notebooks/              # fdsn_inference.ipynb (FDSN download and picking)
├── edge_model_design/deploy/    # edge_rp90 exported to ONNX, fp32 and INT8
├── configs/                # training configs of redpan_motion and edge_rp90
├── tests/                  # pytest suite
├── pyproject.toml
└── README.md
```

## Training

The training code for the two 90 s checkpoints is in this project.

```bash
# Multi-GPU (DDP via torchrun). Point DATA_ROOT at the *_dataset_90s*.h5 directory.
DATA_ROOT=/path/to/input_h5_90sec torchrun --standalone --nproc_per_node=4 \
  scripts/train_rp90_motion.py --config configs/train_rp90_motion.json --num-workers 4
# Single-GPU:
DATA_ROOT=/path/to/input_h5_90sec \
  python scripts/train_rp90_motion.py --config configs/train_rp90_motion.json
```

- `scripts/train_rp90_motion.py` is the driver. It applies the DWA multi-task
  loss with AMP, DDP and DistributedSampler, and passes raw Z to the polarity
  head through `z_raw`. It builds `MTAN_R2UNet_RP90_Motion` from the config.
  Older `_xl` and architecture flags are accepted and ignored. `batch_size` in
  a config is per GPU, so the global batch is `batch_size` times the number of
  GPUs.
- `configs/train_rp90_motion.json` trains `redpan_motion` (`nb_filters`
  `[8,16,24,32,40]`, 543,840 parameters). It is the same file as
  `redpan_motion/checkpoints/redpan_motion/config.json`. Set `data_root` or
  `DATA_ROOT` and the per-dataset `data` block.
- `configs/train_edge_rp90.json` trains EdgeRP90, and is the same file as
  `redpan_motion/checkpoints/edge_rp90/config.json`.
- `redpan_motion/data/dataset.py` holds `MultiDatasetH5`, the loader for
  several datasets at once, with mosaic augmentation, a category whitelist and
  highpass per dataset, and category weights.
- `redpan_motion/training/losses.py` holds `MultiTaskLossWithPolarity` and DWA.

The training HDF5 layout is `waveforms (N,3,9000)`, `labels (N,9000,3)` as
one-hot P/S/N, and `masks (N,9000,2)` for the event mask. `MultiDatasetH5`
documents the full schema for each dataset.

## Reproducing the evaluation

`benchmarks/` builds the 90 s test archives from the public datasets and reproduces
the evaluation tables and figures of the RED-PAN-Motion paper. Its README maps each
table to the commands that produce it and lists the data each command needs. The
PhaseNet+ rows come from runners that are not part of this repository; the scorers
read any such model from its result files (`benchmarks/rpm_bench/extra.py`).
`scripts/benchmarks/device/` holds the scripts that measure latency, energy and
memory on edge hardware.

## Tests

```bash
uv run pytest               # or, in an environment with the package: pytest tests/ -v
```

## Data credits

`redpan60_microseismic` was fine-tuned on these data:

- **AMBER**, the AI-Ready Downhole Microseismic Benchmark Database: three-component
  downhole geophone records from ten datasets. Leung et al. (2026), *Seismological
  Research Letters*, doi:[10.1785/0220260134](https://doi.org/10.1785/0220260134).
  Data: J. Verdon, C. S. Y. Lim, K. Leung, S. Lapins, G. Rodríguez-Pradilla, E. Read
  and M. Werner, Zenodo,
  doi:[10.5281/zenodo.18944111](https://doi.org/10.5281/zenodo.18944111), CC BY 4.0.
- **Utah FORGE**, U.S. Department of Energy (project EE0007080): DAS records of well
  16B during the April 2024 stimulation, from the FOGMORE project (Utah FORGE
  project 3-2417). I. Vera Rodriguez, T. Coleman, D. Podrasky, C. Maldaner, Y. Ma,
  X. Zhu and J. Ajo-Franklin (2026), *Seismological Research Letters* 97(6),
  3947-3962, doi:[10.1785/0220250255](https://doi.org/10.1785/0220250255). The P
  and S labels on the DAS channels start from times predicted with their event
  catalogue and velocity model (Geothermal Data Repository,
  [submission 1744](https://gdr.openei.org/submissions/1744), CC BY 4.0) and were
  refined with automatic pickers, not by an analyst.
- **MiDAS**, the Milun Fault Drilling and All-inclusive Sensing project, Hualien,
  Taiwan, operated by the Institute of Earth Sciences, Academia Sinica: records of
  the borehole seismometers of holes A and B, with manual P and S picks. K.-F. Ma
  (2023), The Milun fault Drilling and All-inclusive Sensing (MiDAS) project,
  International Federation of Digital Seismograph Networks,
  doi:[10.7914/k56t-4215](https://doi.org/10.7914/k56t-4215). K.-F. Ma,
  S. von Specht, L.-W. Kuo, H.-H. Huang, C.-R. Lin, C.-J. Lin, C.-S. Ku, E.-S. Wu,
  C.-Y. Wang, W.-Y. Chang and P. Jousset (2024), Broad-band strain amplification in
  an asymmetric fault zone observed from borehole optical fiber and core,
  *Communications Earth & Environment* 5, 402,
  doi:[10.1038/s43247-024-01558-6](https://doi.org/10.1038/s43247-024-01558-6).
- **STEAD**, the Stanford Earthquake Dataset, used as rehearsal: S. M. Mousavi,
  Y. Sheng, W. Zhu and G. C. Beroza (2019), *IEEE Access* 7, 179464-179476,
  doi:[10.1109/ACCESS.2019.2947848](https://doi.org/10.1109/ACCESS.2019.2947848).

## Citation

If you use RED-PAN-Motion, please cite the RED-PAN paper:

```bibtex
@article{Liao2022,
  title = {RED-PAN: Real-Time Earthquake Detection and Phase-Picking With Multitask Attention Network},
  volume = {60},
  ISSN = {1558-0644},
  url = {http://dx.doi.org/10.1109/TGRS.2022.3205558},
  DOI = {10.1109/tgrs.2022.3205558},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  publisher = {Institute of Electrical and Electronics Engineers (IEEE)},
  author = {Liao,  Wu-Yu and Lee,  En-Jui and Chen,  Da-Yi and Chen,  Po and Mu,  Dawei and Wu,  Yih-Min},
  year = {2022},
  pages = {1–11}
}
```

If you use the SeisBench integration, please also cite SeisBench.
`CITATION.cff` has the software citation.

## License

MIT © 2025 tso1257771. See [LICENSE](LICENSE). Built on the original
[RED-PAN](https://github.com/tso1257771/RED-PAN) architecture.

RED-PAN-Motion uses these open-source projects. None of their code is copied
into this repository.

| project | license | used for |
|---|---|---|
| [PyTorch](https://pytorch.org) | BSD 3-Clause | the models, training and inference |
| [NumPy](https://numpy.org) | BSD 3-Clause | arrays |
| [ObsPy](https://www.obspy.org) | LGPL-3.0 | waveform and station metadata I/O |
| [SeisBench](https://github.com/seisbench/seisbench) | GPL-3.0 | the optional `seisbench` extra, `redpan_motion.integrations.seisbench` |
| [TensorFlow](https://www.tensorflow.org) | Apache 2.0 | the optional `tf` extra, weight conversion only |
