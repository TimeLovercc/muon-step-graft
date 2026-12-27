"""Job leader for queue_runner.py (card 3b2053b1). One shim per job, started by the runner with start_new_session=True, so the
shim is its job's session leader and everything the job starts (train.py, vLLM engine processes, lm-eval workers) is in that
session. On Linux the shim is also a child subreaper, so a grandchild whose parent dies is reparented to the shim and stays in
its process tree.

The shim runs the job's segments in order (training, then GSM8K eval) and skips a segment whose done-marker exists: the trained
model is the checkpoint a resumed job starts from. A STOP file is honoured at every segment boundary (exit 9). The shim kills
its whole session and exits when
  - the runner that started it is gone (its parent pid changed: the runner was SIGKILLed or crashed)   -> exit 125
  - the job passes its own cap (cap_s since the shim started)                                          -> exit 124
  - it receives SIGTERM / SIGINT / SIGHUP (the runner's shutdown)                                      -> exit 143
  - a segment fails                                                                                    -> its exit code (128+N if killed by signal N)
  - a segment leaves processes that survive SIGKILL                                                    -> exit 12
  - the shim itself raises                                                                             -> exit 13
After every segment it kills whatever the segment left in the session (e.g. an engine process that outlived its parent).
Every SHIM_POLL_S it writes a heartbeat {t}; on exit it writes an exit record {t, code, reason, killed, survivors}. A runner
that restarts after a crash charges each orphaned job up to that record (queue_runner.recover_orphans).

python -I job_shim.py <spec.json>
spec: {"name", "segments": [[cmd list, done_marker], ...], "cap_s", "stop_file", "hb", "exit"}
"""
import json
import os
import signal
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proctree import SHIM_POLL_S, job_procs, kill_all  # noqa: E402

SIGS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGS)  # the runner blocks these around its Popen; the mask is inherited
spec = json.load(open(sys.argv[1]))
sid = os.getsid(0)
assert sid == os.getpid(), ("the shim must lead its own session (start_new_session=True)", sid, os.getpid())
ppid0 = os.getppid()
if sys.platform == "linux":
    import ctypes

    PR_SET_CHILD_SUBREAPER = 36
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0, ctypes.get_errno()
t0 = time.time()


def write_json(path, obj):
    json.dump(obj, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def own():
    return job_procs(sid, os.getpid(), {os.getpid()})


def finish(code, reason):
    for s in SIGS:
        signal.signal(s, signal.SIG_IGN)
    killed, survivors = kill_all(own, own)
    write_json(spec["exit"], {"t": time.time(), "code": code, "reason": reason, "killed": killed, "survivors": survivors,
                              "wall_s": time.time() - t0})
    os._exit(code)


def on_signal(signum, frame):
    finish(143, f"signal {signum}")


for s in SIGS:
    signal.signal(s, on_signal)

def reap_orphans(child_pid):
    """Reparented orphans (subreaper) that exited would linger as zombies of the shim: reap them."""
    for c in psutil.Process().children():
        try:
            if c.pid != child_pid and c.status() == psutil.STATUS_ZOMBIE:
                os.waitpid(c.pid, os.WNOHANG)
        except (psutil.NoSuchProcess, ChildProcessError):
            continue


def run_segments():
    for i, (cmd, marker) in enumerate(spec["segments"]):
        if os.path.exists(marker):
            continue
        if os.path.exists(spec["stop_file"]):
            finish(9, "STOP file at segment boundary")
        child = subprocess.Popen(cmd)
        while True:
            rc = child.poll()
            if rc is not None:
                break
            write_json(spec["hb"], {"t": time.time()})
            if os.getppid() != ppid0:
                finish(125, "runner gone")
            if time.time() - t0 > spec["cap_s"]:
                finish(124, "job over its own cap")
            reap_orphans(child.pid)
            time.sleep(SHIM_POLL_S)
        if rc != 0:
            finish(rc if rc > 0 else 128 - rc, f"segment {i} failed (returncode {rc})")
        if own():
            killed, survivors = kill_all(own, own)
            print(json.dumps({"shim": spec["name"], "segment": i, "leftovers_killed": killed, "survivors": survivors}), flush=True)
            if survivors:
                finish(12, f"segment {i} left processes that survived SIGKILL: {survivors}")
    finish(0, "done")


try:
    run_segments()
except Exception as e:  # the shim must always take its session down with it
    finish(13, f"shim exception {e!r}")
