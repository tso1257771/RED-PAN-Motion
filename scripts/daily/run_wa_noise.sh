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
# file is found. An instrument in trouble (a file that cannot be read, a measurement that fails, many pairs
# without data) gets no file and is tried again in a second pass over the unfinished days. If the trouble is
# still there, its rows are written (what could be measured, the rest with the reason in note) and it is listed
# in <out>/<YYYY>/<JJJ>/failed.txt, so one damaged file does not hold a day for ever. A day where more than 5 %
# of the instruments are in trouble never finishes this way.
#
# To stop it: Ctrl-C, or kill <the number in <out>/logs/run.pid>. The day in work ends at once and is done again
# by the next run. The script ends with exit code 0 only when every day finished and no check failed.
#
# The script stops by itself, with the reason on the screen and in <out>/logs/run.log, when
#   - a folder of the settings does not exist
#   - three days in a row find no waveform or no station file (a mount that dropped)
#   - five days in a row fail as a whole (a day with only a few unread instruments does not count)
#   - less than min_free_gb is free on the output disk, or the free space cannot be read
# Every check_every-th finished day is checked with check_wa_noise.py; the result goes to <out>/logs/checks.log.
# First use: one trial day each of the first, a middle and the last year, checked as the README says.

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
                              # file (1: accept any). Set it from the trial days.
max_trouble=0.05              # a day does not finish when more of its instruments (and more than two) have files
                              # that cannot be read or many pairs without data (1: accept any)
lock=1                        # 1: refuse to start while another run writes to the same output (0: do not test)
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
case ",$datadir," in
    *,,*) echo "stopped: datadir is empty or has an empty entry (a comma too many): '$datadir'"; exit 2 ;;
esac
IFS=',' read -r -a roots <<< "$datadir"
for d in "$picks" "$xml_dir" "${roots[@]}"; do
    [ -d "$d" ] || { echo "stopped: folder not found: $d"; exit 2; }
done
mkdir -p "$out/logs" || { echo "stopped: cannot write to $out"; exit 2; }
log="$out/logs/run.log"
say() { echo "$*" | tee -a "$log"; }
if [ "$lock" = 1 ]; then
    exec 9>"$out/logs/run.lock"
    flock -n 9 || { echo "stopped: another run is using $out (if none is, set lock=0 in the settings)"; exit 2; }
fi
echo $$ > "$out/logs/run.pid"
child=""
stop_run() {
    trap - INT TERM
    say "stopped by a signal, $(date '+%F %T'); the day in work is done again by the next run"
    [ -n "$child" ] && kill -TERM "$child" 2>/dev/null && wait "$child" 2>/dev/null
    exit 130
}
trap stop_run INT TERM
declare -A partly             # days of the first pass that only lacked a few instruments

ran=0; unfinished=0; done_before=0; no_picks=0; finished=0; checks_failed=0

one_pass() {   # goes through the days once; returns 0, or the exit code that stops the run
    local row_missing=0 row_bad=0 y j jjj first last free status keep=""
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
                row_missing=0; row_bad=0
                continue
            fi
            free=$(df -Pk "$out" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')
            case "$free" in
                ''|*[!0-9]*) say "stopped: the free space of $out cannot be read"; return 3 ;;
            esac
            [ "$free" -lt "$min_free_gb" ] && { say "stopped: only $free GB free on the output disk"; return 3; }
            # Second pass, for a day that only lacked a few instruments: one that is still in trouble gets its
            # rows with the reason, so one damaged file does not hold a day for ever.
            keep=""
            [ "$1" = 2 ] && [ -n "${partly[$y.$jjj]}" ] && keep="--keep-failed"
            timeout -k 60 "$day_timeout" "$python_bin" "$here/wa_noise_daily.py" -y "$y" -j "$j" --picks "$picks" \
                --datadir "$datadir" --layout "$layout" --xml-dir "$xml_dir" --out "$out" \
                --workers "$n_processes" --max-missing "$max_missing" --max-trouble "$max_trouble" $keep \
                >> "$out/logs/$y.$jjj.log" 2>&1 9>&- &
            child=$!
            wait "$child"
            status=$?
            child=""
            ran=$((ran + 1))
            if [ $status -eq 0 ]; then
                row_missing=0; row_bad=0; finished=$((finished + 1))
                if [ "$check_every" -gt 0 ] && [ $(((finished - 1) % check_every)) -eq 0 ]; then
                    if "$python_bin" "$here/check_wa_noise.py" -y "$y" -j "$j" --picks "$picks" --out "$out" --max-no-waveform "$max_missing" \
                        >> "$out/logs/checks.log" 2>&1; then
                        say "$y/$jjj: CHECK PASSED"
                    else
                        say "$y/$jjj: CHECK FAILED, see $out/logs/checks.log"
                        checks_failed=$((checks_failed + 1))
                    fi
                fi
                continue
            fi
            unfinished=$((unfinished + 1))
            if [ $status -eq 3 ]; then     # a few instruments not read, the rest written: the archive works
                row_missing=0; row_bad=0
                partly[$y.$jjj]=1
                say "$y/$jjj: some instruments could not be read, see $out/$y/$jjj/failed.txt"
                continue
            fi
            row_bad=$((row_bad + 1))
            [ $status -eq 124 ] && say "$y/$jjj: stopped after $day_timeout"
            [ $status -eq 137 ] && say "$y/$jjj: killed (after $day_timeout, or by the system when memory ran out)"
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
say "finished $(date '+%F %T'): day runs $ran, days still unfinished $unfinished, done before $done_before, without picks $no_picks, checks failed $checks_failed"
[ $((ran + done_before)) -eq 0 ] && { say "no day had a pick folder under $picks: check the path"; exit 2; }
[ "$checks_failed" -gt 0 ] && say "$checks_failed checks failed: read $out/logs/checks.log before the output is used"
exit $(( (unfinished > 0) || (checks_failed > 0) ))
