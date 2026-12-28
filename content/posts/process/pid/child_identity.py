"""Watch only this script's two temporary children exit on EOF. Linux, Python 3.9+."""
import os
from pathlib import Path
import select
import subprocess
import sys


def identity(record):
    # pid (comm) state ppid ... starttime ... . comm may have spaces and ')'.
    head, end, suffix = record.rpartition(b")")
    pid, start, name = head.partition(b" (")
    fields = suffix.split()
    if not (end and start and len(fields) >= 20):
        raise ValueError("Incomplete stat record")
    return int(pid), name, int(fields[19])  # suffix begins at field 3


def watch_once():
    program = "import sys; print('ready', flush=True); sys.stdin.buffer.read(); print('finished')"
    with subprocess.Popen([sys.executable, "-I", "-B", "-c", program],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        if child.stdout.readline() != b"ready\n":
            raise RuntimeError("Child did not start")
        stat = Path("/proc") / str(child.pid) / "stat"
        pid, name, tick = identity(stat.read_bytes())
        if pid != child.pid:
            raise RuntimeError("Unexpected PID")
        print("pid", pid, "comm", repr(name), "start ticks", tick)
        fd = None
        if hasattr(os, "pidfd_open"):
            try:
                fd = os.pidfd_open(child.pid)
            except OSError as error:
                print("pidfd unavailable:", error)
        else:
            print("pidfd_open unavailable in this interpreter")
        try:
            if fd is not None:
                watcher = select.poll()
                watcher.register(fd, select.POLLIN)
                if watcher.poll(0):
                    raise RuntimeError("Child ended before EOF")
            child.stdin.close()  # child's own completion condition
            if fd is not None:
                events = watcher.poll(5000)
                if not any(i == fd and flags & select.POLLIN for i, flags in events):
                    raise RuntimeError("No exit event")
                print("exit event before wait")
            if child.wait(timeout=5) != 0 or child.stdout.read() != b"finished\n":
                raise RuntimeError("Unexpected completion")
            print("finished, status 0, reaped")
        finally:
            if fd is not None:
                os.close(fd)
    return pid, tick


def artificial(tick):
    return b"4200 (job ) helper) S " + b"0 " * 18 + str(tick).encode() + b" 0\n"


def main():
    before, after = (identity(artificial(t)) for t in (1500, 1720))
    if before[:2] != after[:2] or before[2] != 1500 or after[2] != 1720:
        raise AssertionError("Synthetic PID comparison failed")
    print("synthetic snapshots:", before, after)
    if sys.platform != "linux":
        raise SystemExit("Use Linux with procfs for live observations")
    for _ in range(2):
        watch_once()


if __name__ == "__main__":
    main()
