#!/bin/bash
# Wood-Anderson amplitudes with their noise for picks that already exist. No model, no GPU.
# Edit the settings below, then run:
#
#     bash scripts/daily/run_wa_noise.sh
#
# The pick CSVs are only read. Output: <out>/<YYYY>/<JJJ>/wa_<NET>.<STA>.<LOC>.<CHN2>.csv.gz, one row per
# P-S pair (columns: redpan_motion/wa_noise.py). A finished day gets a .done marker and is skipped the next
# time, and a finished instrument is skipped inside an unfinished day, so running the script again resumes.
# A day stops before it writes anything when a folder is missing or no waveform of the day is found.

# ------------------------------ settings ------------------------------
python_bin=python             # a Python with redpan_motion installed
picks=/path/to/redpan_picks   # <picks>/<YYYY>/<JJJ>/picks_<NET>.<STA>.<LOC>.<CHN2>.csv
datadir=/path/to/day_archive  # one root, or several separated by commas
layout=cwa                    # cwa:    <datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>
                              # sacday: <datadir>/<YYYY>.<JJJ>/<NET>.<STA>.<CHN>.<LOC>.<YYYY>.<JJJ>.sac
xml_dir=/path/to/stationxml   # folder of <NET>.<STA>.xml
out=/path/to/wa_noise         # output root; the log of each day goes to <out>/logs/
n_processes=16                # processes at a time, about 1 GB of memory each

# Days from (y0, j0) to (y1, j1), j = day of year.
y0=2012; j0=1
y1=2012; j1=366
# ----------------------------------------------------------------------

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(dirname "$(dirname "$here")")${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out/logs"

echo "Wood-Anderson amplitudes with noise, started $(date '+%F %T')"
bad=0
for y in $(seq "$y0" "$y1"); do
    first=1; last=366
    [ "$y" = "$y0" ] && first=$j0
    [ "$y" = "$y1" ] && last=$j1
    for j in $(seq "$first" "$last"); do
        jjj=$(printf %03d "$j")
        [ -d "$picks/$y/$jjj" ] || continue
        [ -f "$out/$y/$jjj/.done" ] && continue
        "$python_bin" "$here/wa_noise_daily.py" -y "$y" -j "$j" --picks "$picks" --datadir "$datadir" \
            --layout "$layout" --xml-dir "$xml_dir" --out "$out" --workers "$n_processes" \
            >> "$out/logs/$y.$jjj.log" 2>&1
        status=$?
        if [ $status -ne 0 ]; then
            bad=$((bad + 1))
            echo "$y/$jjj: exit code $status, see $out/logs/$y.$jjj.log"
            [ $status -eq 2 ] && { echo "stopped: a folder is missing or the day has no waveform"; exit 2; }
        fi
    done
done
echo "finished $(date '+%F %T'), days with a problem: $bad"
exit $((bad > 0))
