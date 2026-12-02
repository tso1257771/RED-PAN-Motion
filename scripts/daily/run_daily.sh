#!/bin/bash
# RED-PAN-Motion daily picking. Edit the settings below, then run:
#
#     bash scripts/daily/run_daily.sh
#
# Every day is split into n_processes shares that run in parallel. Each share is
# a new process that exits when it is done, so memory is released after every
# day. A finished day gets a .done marker and is skipped the next time, so
# running the script again resumes where it stopped.

# ------------------------------ settings ------------------------------
python_bin=python             # a Python with redpan_motion installed
datadir=/path/to/day_archive  # <datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>
out=/path/to/redpan_picks     # picks go to <out>/<YYYY>/<JJJ>/, logs to <out>/logs/
xml_dir=""                    # folder of <NET>.<STA>.xml for amplitudes; "" for none
ckpt=redpan_motion            # redpan_motion, edge_rp90, redpan_60s, or a .pt file
                              # (records are resampled to 100 Hz; for kHz records and
                              #  redpan60_microseismic use scripts/microseismic_inference.py)
n_processes=8                 # processes at a time
gpu="0"                       # GPUs given in turn: "0", "0,1", or "" for CPU only
overwrite=no                  # yes: pick again days and instruments already done

# Days from (y0, j0) to (y1, j1), j = day of year, either direction.
# Leave y0 empty for yesterday (UTC), and y1 empty for one day.
y0=""; j0=""
y1=""; j1=""
# ----------------------------------------------------------------------

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(dirname "$(dirname "$here")")${PYTHONPATH:+:$PYTHONPATH}"

args=(-n "$n_processes" --gpu "$gpu" --datadir "$datadir" --out "$out" --ckpt "$ckpt")
[ -n "$xml_dir" ] && args+=(--xml-dir "$xml_dir")
[ "$overwrite" = yes ] && args+=(--overwrite)
[ -n "$y0" ] && args+=(--y0 "$y0" --j0 "$j0")
[ -n "$y1" ] && args+=(--y1 "$y1" --j1 "$j1")

echo "RED-PAN-Motion daily picking, started $(date '+%F %T')"
"$python_bin" "$here/multiprocess_redpan_motion.py" "${args[@]}"
status=$?
echo "finished $(date '+%F %T') (exit $status)"
exit $status
