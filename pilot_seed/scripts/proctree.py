"""Process-tree kill shared by queue_runner.py and job_shim.py (card 3b2053b1).

A job's processes are found three ways, so none is missed: every live process of ours whose session id is the job's (each
job's shim leads its own session), the shim's descendants (on Linux the shim is a child subreaper, so orphaned grandchildren
stay its descendants), and every live process of ours whose environment carries GRAFT_RUNNER_OUT=<outputs dir> (set on every
job, inherited by everything it starts, also by a process that left the session with setsid). When a pid may already have
been reused (a reaped shim, a crashed runner's ledger), the runner kills only processes that carry its marker.
Kill = SIGTERM, SIGKILL after GRACE_S, then a recount with the same collector; whatever is still alive is a survivor.
"""
import os
import signal

import psutil

GRACE_S = 30
SHIM_POLL_S = 2
MARKER = "GRAFT_RUNNER_OUT"


def _ours():
    me = os.getuid()
    for p in psutil.process_iter(["uids", "status"]):
        if p.info["uids"] is None or p.info["uids"].real != me or p.info["status"] == psutil.STATUS_ZOMBIE:
            continue
        yield p


def session_procs(sid, exclude):
    out = []
    for p in _ours():
        if p.pid in exclude:
            continue
        try:
            if os.getsid(p.pid) == sid:
                out.append(p)
        except (ProcessLookupError, PermissionError):
            continue
    return out


def tree_procs(pid, exclude):
    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    out = []
    for p in procs:
        try:
            if p.pid not in exclude and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p)
        except psutil.NoSuchProcess:
            continue
    return out


def job_procs(sid, leader, exclude):
    procs = {p.pid: p for p in session_procs(sid, exclude)}
    procs.update({p.pid: p for p in tree_procs(leader, exclude)})
    return list(procs.values())


def is_marked(p, value):
    """True / False for a readable process, None when it is gone or its environment cannot be read."""
    try:
        env = p.environ()
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
        return None
    return MARKER in env and env[MARKER] == value


def marked(procs, value):
    return [p for p in procs if is_marked(p, value)]


def marked_procs(value, exclude):
    return marked([p for p in _ours() if p.pid not in exclude], value)


def pid_is_marked(pid, value):
    try:
        return is_marked(psutil.Process(pid), value)
    except psutil.NoSuchProcess:
        return None


def kill_procs(procs):
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(procs, timeout=GRACE_S)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            continue
    psutil.wait_procs(alive, timeout=10)


def kill_all(collect, recount):
    """Kill what collect() returns; return (number signalled, sorted pids that recount() still finds alive)."""
    procs = collect()
    kill_procs(procs)
    return len(procs), sorted(p.pid for p in recount())
