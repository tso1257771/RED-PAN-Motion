#!/usr/bin/env python
"""Run the daily worker (``redpan_motion_daily.py``) over a range of days.

Each day is split into ``-n`` shares, and ``-n`` processes run at a time. Every
(day, share) is a new process that exits when its share is done, so the memory
of each day is returned to the system before the next one starts, however long
the range. A process that is free takes the next share at once, so a slow share
does not hold up the next day.

GPUs are given to the processes in turn (``--gpu 0,1``; ``--gpu ""`` for CPU). A day
with a ``.done`` marker is skipped, so the same command resumes an interrupted
run. Each share writes its log to ``<out>/logs/<YYYY>.<JJJ>_<share>.log``.

Every argument not listed below goes to the worker unchanged (``--datadir``,
``--ckpt``, ``--xml-dir``, thresholds, ...); see ``redpan_motion_daily.py -h``.

    PYTHONPATH=. python scripts/daily/multiprocess_redpan_motion.py -n 8 --gpu 0,1 \\
        --y0 2024 --j0 1 --y1 2024 --j1 31 --datadir /data/archive --out outputs/redpan_picks

Without ``--y0``/``--j0`` the day is yesterday (UTC); without ``--y1``/``--j1`` only
the first day is run.
"""
import argparse
import os
import subprocess
import sys
import time
from collections import deque

from obspy import UTCDateTime

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "redpan_motion_daily.py")


def day_range(y0, j0, y1, j1):
    """(year, julday) from the first day to the last, in either direction."""
    a = UTCDateTime(year=y0, julday=j0)
    b = UTCDateTime(year=y1, julday=j1)
    step = 86400 if b >= a else -86400
    days, t = [], a
    while (t <= b) if step > 0 else (t >= b):
        days.append((t.year, t.julday))
        t += step
    return days


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="RED-PAN-Motion over a range of days, a new process per day and share",
        epilog="Other arguments are passed to redpan_motion_daily.py.")
    ap.add_argument("-n", "--num-processes", type=int, default=4,
                    help="processes at a time, and the shares each day is split into")
    ap.add_argument("--gpu", default="0", help="GPUs given in turn: '0', '0,1', or '' for CPU")
    ap.add_argument("--y0", type=int, help="first day: year (default yesterday, UTC)")
    ap.add_argument("--j0", type=int, help="first day: day of year")
    ap.add_argument("--y1", type=int, help="last day: year (default the first day)")
    ap.add_argument("--j1", type=int, help="last day: day of year")
    ap.add_argument("--out", required=True, help="root of the pick CSVs (also passed on)")
    ap.add_argument("--overwrite", action="store_true",
                    help="run days with .done again and pick again over existing CSVs")
    a, passthrough = ap.parse_known_args(argv)
    if a.y0 is None:
        y = UTCDateTime() - 86400
        a.y0, a.j0 = y.year, y.julday
    elif a.j0 is None:
        ap.error("--y0 needs --j0")
    if a.y1 is None:
        a.y1, a.j1 = a.y0, a.j0
    elif a.j1 is None:
        ap.error("--y1 needs --j1")
    if a.num_processes < 1:
        ap.error("-n must be at least 1")
    return a, passthrough


def main(argv=None):
    a, passthrough = parse_args(argv)
    n = a.num_processes
    gpus = [g.strip() for g in a.gpu.split(",")] if a.gpu.strip() else [""]
    log_dir = os.path.join(a.out, "logs")
    os.makedirs(log_dir, exist_ok=True)

    days = day_range(a.y0, a.j0, a.y1, a.j1)
    done = os.path.join(a.out, "{:04d}", "{:03d}", ".done")
    todo = [d for d in days if a.overwrite or not os.path.exists(done.format(*d))]
    jobs = deque((y, j, k) for y, j in todo for k in range(n))
    print(f"{len(days)} days, {len(days) - len(todo)} already done; {len(jobs)} shares "
          f"on {n} processes, GPU {a.gpu or 'none (CPU)'}", flush=True)

    def start(slot, job):
        y, j, k = job
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus[slot % len(gpus)]
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.setdefault(var, "1")
        cmd = [sys.executable, WORKER, "-y", str(y), "-j", str(j), "-i", str(k), "-n", str(n),
               "--out", a.out] + (["--overwrite"] if a.overwrite else []) + passthrough
        log = open(os.path.join(log_dir, f"{y:04d}.{j:03d}_{k}.log"), "a")
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        return proc, log, time.time()

    running, failed, finished = {}, [], 0
    try:
        while jobs or running:
            for slot in range(n):
                if slot not in running and jobs:
                    job = jobs.popleft()
                    running[slot] = (job, *start(slot, job))
            time.sleep(1)
            for slot, (job, proc, log, t) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                log.close()
                del running[slot]
                finished += 1
                y, j, k = job
                if rc != 0:
                    failed.append(job)
                state = "ok" if rc == 0 else f"exit {rc}, see {log.name}"
                day_done = "  day complete" if os.path.exists(done.format(y, j)) else ""
                print(f"{y:04d}/{j:03d} share {k + 1}/{n}: {state} ({time.time() - t:.0f} s)"
                      f"{day_done}", flush=True)
    except KeyboardInterrupt:
        for _, proc, log, _ in running.values():
            proc.terminate()
        for _, proc, log, _ in running.values():
            proc.wait()
            log.close()
        print("stopped; run the same command again to resume", flush=True)
        return 130

    left = [d for d in days if not os.path.exists(done.format(*d))]
    print(f"finished {finished} shares, {len(failed)} with errors; "
          f"{len(days) - len(left)}/{len(days)} days complete", flush=True)
    if left:
        print("not complete (no data, data still arriving, or errors): "
              + ", ".join(f"{y:04d}/{j:03d}" for y, j in left[:20])
              + (" ..." if len(left) > 20 else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
