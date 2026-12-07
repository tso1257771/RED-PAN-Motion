#!/bin/bash
# Wood-Anderson amplitudes with their noise for picks that already exist. No model, no GPU.
# Edit the settings below, then run:
#
#     bash scripts/daily/run_wa_noise.sh
#
# The pick CSVs are only read. Output: <out>/<YYYY>/<JJJ>/wa_<NET>.<STA>.<LOC>.<CHN2>.csv.gz, one row per
# P-S pair (columns: redpan_motion/wa_noise.py). A finished day gets a .done marker and is skipped the next
# time, and a finished instrument is skipped inside an unfinished day, so running the script again resumes.
# A day stops before it writes anything when a folder is missing, no waveform of the day is found, or no station
# file is found. An instrument whose files cannot be read gets no file and is tried again: the script goes
# through the days twice, and any later run tries once more.
#
# The script stops by itself, with the reason on the screen and in <out>/logs/run.log, when
#   - a folder of the settings does not exist
#   - three days in a row find no waveform or no station file (a mount that dropped)
#   - five days in a row do not finish
#   - less than min_free_gb is free on the output disk
# Every check_every-th finished day is checked with check_wa_noise.py; the result goes to <out>/logs/checks.log.
# First use: set the dates to three days, run, and read the PASSED or FAILED line of each day.

# ------------------------------ settings ------------------------------
python_bin=python             # a Python with redpan_motion installed
picks=/path/to/redpan_picks   # <picks>/<YYYY>/<JJJ>/picks_<NET>.<STA>.<LOC>.<CHN2>.csv
datadir=/path/to/day_archive  # one root, or several separated by commas
layout=cwa                    # cwa:    <datadir>/<NETDIR>/A/<YYYY>/<JJJ>/<STA>/<STA>.<NET>.<LOC>.<CHN>.<YYYY>.<JJJ>
                              # sacday: <datadir>/<YYYY>.<JJJ>/<NET>.<STA>.<CHN>.<LOC>.<YYYY>.<JJJ>.sac
xml_dir=/path/to/stationxml   # folder of <NET>.<STA>.xml
out=/path/to/wa_noise         # output root; the log of each day goes to <out>/logs/
n_processes=16                # processes at a time, up to 2 GB of memory each
max_missing=0.05              # a day does not finish when more of its instruments with picks have no waveform
                              # file (1: accept any). Set it from the three-day trial.
check_every=20                # check every n-th finished day (0: never)
day_timeout=12h               # a day that runs longer is stopped (a mount that hangs)
min_free_gb=20                # stop when the output disk has less free space

# Days from (y0, j0) to (y1, j1), j = day of year.
y0=2012; j0=1
y1=2012; j1=366
# ----------------------------------------------------------------------

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(dirname "$(dirname "$here")")${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for d in "$picks" "$xml_dir" $(echo "$datadir" | tr ',' ' '); do
    [ -d "$d" ] || { echo "stopped: folder not found: $d"; exit 2; }
done
mkdir -p "$out/logs" || { echo "stopped: cannot write to $out"; exit 2; }
log="$out/logs/run.log"
say() { echo "$*" | tee -a "$log"; }

ran=0; unfinished=0; done_before=0; no_picks=0; finished=0

one_pass() {   # goes through the days once; returns 0, or the exit code that stops the run
    local row_missing=0 row_bad=0 y j jjj first last free status
    unfinished=0
    for y in $(seq "$y0" "$y1"); do
        first=1; last=366
        [ "$y" = "$y0" ] && first=$j0
        [ "$y" = "$y1" ] && last=$j1
        for j in $(seq "$first" "$last"); do
            jjj=$(printf %03d "$j")
            if [ ! -d "$picks/$y/$jjj" ]; then
                [ "$1" = 1 ] && [ "$j" -lt 366 ] && no_picks=$((no_picks + 1))
                continue
            fi
            if [ -f "$out/$y/$jjj/.done" ]; then
                [ "$1" = 1 ] && done_before=$((done_before + 1))
                continue
            fi
            free=$(df -Pk "$out" | awk 'NR==2 {print int($4 / 1048576)}')
            [ "$free" -lt "$min_free_gb" ] && { say "stopped: only $free GB free on the output disk"; return 3; }
            timeout "$day_timeout" "$python_bin" "$here/wa_noise_daily.py" -y "$y" -j "$j" --picks "$picks" \
                --datadir "$datadir" --layout "$layout" --xml-dir "$xml_dir" --out "$out" \
                --workers "$n_processes" --max-missing "$max_missing" >> "$out/logs/$y.$jjj.log" 2>&1
            status=$?
            ran=$((ran + 1))
            if [ $status -eq 0 ]; then
                row_missing=0; row_bad=0; finished=$((finished + 1))
                if [ "$check_every" -gt 0 ] && [ $(((finished - 1) % check_every)) -eq 0 ]; then
                    if "$python_bin" "$here/check_wa_noise.py" -y "$y" -j "$j" --picks "$picks" --out "$out" --max-no-waveform "$max_missing" \
                        >> "$out/logs/checks.log" 2>&1; then
                        say "$y/$jjj: CHECK PASSED"
                    else
                        say "$y/$jjj: CHECK FAILED, see $out/logs/checks.log"
                    fi
                fi
                continue
            fi
            unfinished=$((unfinished + 1)); row_bad=$((row_bad + 1))
            [ $status -eq 124 ] && say "$y/$jjj: stopped after $day_timeout"
            say "$y/$jjj: exit code $status, see $out/logs/$y.$jjj.log"
            if [ $status -eq 2 ]; then row_missing=$((row_missing + 1)); else row_missing=0; fi
            [ $row_missing -ge 3 ] && { say "stopped: three days in a row without waveforms or station files"; return 2; }
            [ $row_bad -ge 5 ] && { say "stopped: five days in a row did not finish"; return 1; }
        done
    done
    return 0
}

say "Wood-Anderson amplitudes with noise, started $(date '+%F %T')"
one_pass 1 || exit $?
if [ "$unfinished" -gt 0 ]; then
    say "second pass over $unfinished unfinished days, $(date '+%F %T')"
    one_pass 2 || exit $?
fi
say "finished $(date '+%F %T'): day runs $ran, days still unfinished $unfinished, done before $done_before, without picks $no_picks"
[ $((ran + done_before)) -eq 0 ] && { say "no day had a pick folder under $picks: check the path"; exit 2; }
exit $((unfinished > 0))
