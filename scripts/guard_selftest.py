"""CPU self-test of the card-hour cap and process-tree shutdown (card 3b2053b1). No model, no GPU: the real queue_runner.py
and job_shim.py run sleeper process trees (argv[0] set to a per-scenario token) with a stub nvidia-smi first on PATH.
Run by `run_registered.sh --precheck` on the GPU machine (CUDA_VISIBLE_DEVICES="") and gates --smoke; also runnable on a Mac.

Scenarios (each in its own outputs dir under WORK):
  per_job_cap       one job passes its own 15 s cap while a SIGTERM-ignoring job runs beside it -> exit 5, both trees dead
  cumulative_cap    two jobs, cap 30 card-s -> exit 4, both trees dead, ledger >= 30 card-s
  sigterm           SIGTERM to the runner while a job runs a child that left the session with setsid -> exit 10, nothing left
  nvidia_smi_raises nvidia-smi starts failing (check=True raises) -> exit 10 with the traceback, nothing left
  runner_sigkill    SIGKILL to the runner -> each shim kills its own tree; a restart (--sweep) charges the orphan time
  stop_and_resume   STOP mid-job -> the shim stops at the train/eval boundary, exit 9; resume runs only the missing segment;
                    a segment that leaves a background process gets it killed by the shim
  card_memory       an assigned card reports 88,500 MiB -> exit 8, nothing left
  lock_and_ledger   a second runner on the same outputs refuses to start; a runner refuses a missing ledger with logs present
Pass = every expectation holds and no process carrying the token or the outputs marker survives.

python -I guard_selftest.py <WORK dir> <report.json>
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proctree import MARKER, kill_procs  # noqa: E402

WORK, REPORT = os.path.abspath(sys.argv[1]), sys.argv[2]
FLAGS = os.path.join(WORK, "flags")
BIN = os.path.join(WORK, "bin")
SLEEP = 600
STUB = """#!/bin/sh
case "$*" in *query-compute-apps*) exit 0 ;; esac
if [ -e "$GUARD_FLAGS/smi_fail" ]; then echo "stub nvidia-smi failure" >&2; exit 9; fi
if [ -e "$GUARD_FLAGS/smi_high" ]; then echo "0, 1200"; echo "1, 88500"; exit 0; fi
echo "0, 1200"
echo "1, 900"
"""


def tree(tok):
    return ["bash", "-c", f"(exec -a {tok} sleep {SLEEP}) & (exec -a {tok} sleep {SLEEP}) & wait"]


def term_ignoring(tok):
    return ["bash", "-c", f"trap '' TERM; (trap '' TERM; exec -a {tok} sleep {SLEEP}) & wait"]


def setsid_escape(tok):
    code = f"import subprocess; subprocess.Popen(['bash', '-c', 'exec -a {tok} sleep {SLEEP}'], start_new_session=True).wait()"
    return [sys.executable, "-I", "-c", code]


def job(name, segments, cap_s):
    return {"name": name, "segments": segments, "done": segments[-1][1], "cap_h": cap_s / 3600, "accept_rc": [0], "smoke": False}


def leftovers(tok, out):
    found = []
    for p in psutil.process_iter(["uids", "status"]):
        if p.info["uids"] is None or p.info["uids"].real != os.getuid() or p.info["status"] == psutil.STATUS_ZOMBIE:
            continue
        try:
            cmd = p.cmdline()
            env = p.environ()
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        if (cmd and cmd[0] == tok) or (MARKER in env and env[MARKER] == out):
            found.append(p)
    return found


def token_procs(tok):
    out = []
    for p in psutil.process_iter(["uids", "status"]):
        if p.info["uids"] is None or p.info["uids"].real != os.getuid() or p.info["status"] == psutil.STATUS_ZOMBIE:
            continue
        try:
            if p.cmdline()[:1] == [tok]:
                out.append((p.pid, os.getsid(p.pid)))
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess, ProcessLookupError):
            continue
    return out


def wait_leftovers_gone(tok, out, limit_s):
    t0 = time.time()
    while leftovers(tok, out) and time.time() - t0 < limit_s:
        time.sleep(0.5)
    return time.time() - t0


class Scenario:
    def __init__(self, name):
        self.name, self.tok = name, f"graftguard_{name}"
        self.out = os.path.join(WORK, name)
        shutil.rmtree(self.out, ignore_errors=True)
        os.makedirs(self.out)
        self.checks = {}

    def runner(self, stage, jobs, gpus, cap_card_h):
        data = os.path.join(self.out, "jobs.json")
        json.dump(jobs, open(data, "w"), indent=1)
        env = dict(os.environ, PATH=BIN + os.pathsep + os.environ["PATH"], GUARD_FLAGS=FLAGS)
        log = open(os.path.join(self.out, f"runner_{stage}.log"), "a")
        return subprocess.Popen([sys.executable, "-I", f"{HERE}/queue_runner.py", stage, "--base", "guardtest", "--out", self.out, "--data", data,
                                 "--gpus", gpus, "--cap_card_h", str(cap_card_h)], env=env, stdout=log, stderr=subprocess.STDOUT)

    def ledger(self):
        return json.load(open(os.path.join(self.out, "ledger.json")))

    def wait_token(self, n, limit_s):
        t0 = time.time()
        while len(token_procs(self.tok)) < n and time.time() - t0 < limit_s:
            time.sleep(0.2)

    def finish(self):
        left = leftovers(self.tok, self.out)
        self.checks["no_survivors"] = not left
        self.checks["survivor_pids"] = [p.pid for p in left]
        kill_procs(left)  # cleanup even when the scenario failed
        self.checks["pass"] = all(v for k, v in self.checks.items() if isinstance(v, bool))
        return self.checks


def per_job_cap():
    s = Scenario("per_job_cap")
    m = os.path.join(s.out, "never")
    t0 = time.time()
    p = s.runner("guardtest", [job("short_cap", [[tree(s.tok), m + "1"]], 15), job("term_ignoring", [[term_ignoring(s.tok), m + "2"]], 600)], "0,1", 1.0)
    s.wait_token(3, 10)
    s.checks["token_procs_started"] = len(token_procs(s.tok)) >= 3
    rc = p.wait(timeout=150)
    wall = time.time() - t0
    L = s.ledger()
    s.checks.update({"exit_5": rc == 5, "rc": rc, "wall_s": wall, "card_s": L["card_seconds"],
                     "card_s_counts_both_jobs": (wall - 3) + 15 <= L["card_seconds"] <= 2 * wall,
                     "ledger_running_empty": L["running"] == {}, "last_event": L["events"][-1]["msg"]})
    return s.finish()


def cumulative_cap():
    s = Scenario("cumulative_cap")
    m = os.path.join(s.out, "never")
    p = s.runner("guardtest", [job("a", [[tree(s.tok), m + "1"]], 600), job("b", [[tree(s.tok), m + "2"]], 600)], "0,1", 30 / 3600)
    rc = p.wait(timeout=120)
    L = s.ledger()
    s.checks.update({"exit_4": rc == 4, "rc": rc, "card_s": L["card_seconds"], "card_s_ge_30": L["card_seconds"] >= 30,
                     "ledger_running_empty": L["running"] == {}, "last_event": L["events"][-1]["msg"]})
    return s.finish()


def sigterm():
    s = Scenario("sigterm")
    m = os.path.join(s.out, "never")
    t0 = time.time()
    p = s.runner("guardtest", [job("tree", [[tree(s.tok), m + "1"]], 600), job("escaped", [[setsid_escape(s.tok), m + "2"]], 600)], "0,1", 1.0)
    s.wait_token(3, 10)
    s.checks["escaped_child_leads_own_session"] = any(pid == sid for pid, sid in token_procs(s.tok))
    time.sleep(3)
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=90)
    wall = time.time() - t0
    L = s.ledger()
    s.checks.update({"exit_10": rc == 10, "rc": rc, "wall_s": wall, "card_s": L["card_seconds"],
                     "card_s_counts_both_jobs": 2 * (wall - 4) <= L["card_seconds"] <= 2 * wall,
                     "ledger_running_empty": L["running"] == {}, "last_event": L["events"][-1]["msg"]})
    return s.finish()


def nvidia_smi_raises():
    s = Scenario("nvidia_smi_raises")
    m = os.path.join(s.out, "never")
    p = s.runner("guardtest", [job("a", [[tree(s.tok), m + "1"]], 600), job("b", [[tree(s.tok), m + "2"]], 600)], "0,1", 1.0)
    s.wait_token(4, 10)
    open(os.path.join(FLAGS, "smi_fail"), "w").close()
    rc = p.wait(timeout=90)
    os.remove(os.path.join(FLAGS, "smi_fail"))
    L = s.ledger()
    ev = L["events"][-1]
    s.checks.update({"exit_10": rc == 10, "rc": rc, "traceback_recorded": "CalledProcessError" in ev["detail"]["traceback"],
                     "ledger_running_empty": L["running"] == {}, "last_event": ev["msg"]})
    return s.finish()


def runner_sigkill():
    s = Scenario("runner_sigkill")
    m = os.path.join(s.out, "never")
    p = s.runner("guardtest", [job("tree", [[tree(s.tok), m + "1"]], 600), job("term_ignoring", [[term_ignoring(s.tok), m + "2"]], 600)], "0,1", 1.0)
    s.wait_token(3, 10)
    time.sleep(3)
    p.kill()
    p.wait()
    t_kill = time.time()
    s.checks["orphans_gone_within_s"] = wait_leftovers_gone(s.tok, s.out, 90)
    s.checks["shims_killed_own_trees"] = not leftovers(s.tok, s.out)
    before = s.ledger()
    exits = [json.load(open(r["exit"])) for r in before["running"].values()]
    s.checks["exit_records_runner_gone"] = len(exits) == 2 and all(e["reason"] == "runner gone" for e in exits)
    p2 = s.runner("sweep", [], "0,1", 1.0)
    rc2 = p2.wait(timeout=60)
    after = s.ledger()
    rec = [e for e in after["events"] if e["msg"] == "orphan recovered"]
    expected = sum(e["t"] for e in exits) - 2 * before["last_tick"]
    s.checks.update({"restart_exit_0": rc2 == 0, "orphans_recovered_2": len(rec) == 2,
                     "orphan_charge_s": after["card_seconds"] - before["card_seconds"], "expected_charge_s": expected,
                     "orphan_time_charged": abs(after["card_seconds"] - before["card_seconds"] - expected) < 1e-6,
                     "term_ignoring_needed_sigkill": max(e["t"] for e in exits) - t_kill > 25,
                     "ledger_running_empty": after["running"] == {}})
    return s.finish()


def stop_and_resume():
    s = Scenario("stop_and_resume")
    c1, c2 = os.path.join(s.out, "count_seg1"), os.path.join(s.out, "count_seg2")
    m1, m2, m3 = (os.path.join(s.out, x) for x in ("seg1_done", "seg2_done", "leaver_done"))
    segs = [[["bash", "-c", f"echo x >> {c1}; sleep 12; touch {m1}"], m1], [["bash", "-c", f"echo x >> {c2}; sleep 2; touch {m2}"], m2]]
    leaver = [[["bash", "-c", f"(exec -a {s.tok} sleep {SLEEP}) & touch {m3}"], m3]]
    jobs = [job("two_segments", segs, 600), job("leaver", leaver, 600)]
    p = s.runner("guardtest", jobs, "0,1", 1.0)
    time.sleep(4)
    open(os.path.join(s.out, "STOP"), "w").close()
    rc1 = p.wait(timeout=90)
    lines = lambda f: len(open(f).read().splitlines()) if os.path.exists(f) else 0
    first = {"seg1": lines(c1), "seg2": lines(c2), "m1": os.path.exists(m1), "m2": os.path.exists(m2)}
    card1 = s.ledger()["card_seconds"]
    leaver_log = open(os.path.join(s.out, "logs", "leaver.log")).read()
    os.remove(os.path.join(s.out, "STOP"))
    p2 = s.runner("guardtest", jobs, "0,1", 1.0)
    rc2 = p2.wait(timeout=90)
    L = s.ledger()
    starts = [e["job"] for e in L["events"] if e["msg"] == "start"]
    s.checks.update({"first_exit_9": rc1 == 9, "rc1": rc1, "first_state": first,
                     "stopped_at_segment_boundary": first == {"seg1": 1, "seg2": 0, "m1": True, "m2": False},
                     "leaver_leftover_killed_by_shim": '"leftovers_killed": 1' in leaver_log,
                     "resume_exit_0": rc2 == 0, "rc2": rc2,
                     "resume_ran_only_missing_segment": lines(c1) == 1 and lines(c2) == 1 and os.path.exists(m2),
                     "done_job_not_relaunched": starts.count("leaver") == 1,
                     "ledger_grew_across_runs": L["card_seconds"] > card1, "card_s": L["card_seconds"]})
    return s.finish()


def card_memory():
    s = Scenario("card_memory")
    m = os.path.join(s.out, "never")
    p = s.runner("guardtest", [job("a", [[tree(s.tok), m + "1"]], 600)], "1", 1.0)
    s.wait_token(2, 10)
    open(os.path.join(FLAGS, "smi_high"), "w").close()
    rc = p.wait(timeout=90)
    os.remove(os.path.join(FLAGS, "smi_high"))
    L = s.ledger()
    s.checks.update({"exit_8": rc == 8, "rc": rc, "max_card_mib_1": L["max_card_mib"]["1"], "ledger_running_empty": L["running"] == {}})
    return s.finish()


def lock_and_ledger():
    s = Scenario("lock_and_ledger")
    m = os.path.join(s.out, "never")
    jobs = [job("a", [[tree(s.tok), m + "1"]], 600)]
    p = s.runner("guardtest", jobs, "0", 1.0)
    s.wait_token(2, 10)
    n_before = len(leftovers(s.tok, s.out))
    p2 = s.runner("guardtest", jobs, "1", 1.0)
    rc2 = p2.wait(timeout=30)
    n_after = len(leftovers(s.tok, s.out))
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=90)
    os.remove(os.path.join(s.out, "ledger.json"))
    p3 = s.runner("guardtest", jobs, "0", 1.0)
    rc3 = p3.wait(timeout=30)
    log = open(os.path.join(s.out, "runner_guardtest.log")).read()
    s.checks.update({"second_runner_refused": rc2 != 0 and "BlockingIOError" in log, "nothing_extra_launched": n_after == n_before,
                     "first_exit_10": rc == 10, "missing_ledger_refused": rc3 != 0 and "refusing to reset" in log,
                     "nothing_launched_without_ledger": not leftovers(s.tok, s.out)})
    return s.finish()


SCENARIOS = [per_job_cap, cumulative_cap, sigterm, nvidia_smi_raises, runner_sigkill, stop_and_resume, card_memory, lock_and_ledger]

os.makedirs(FLAGS, exist_ok=True)
os.makedirs(BIN, exist_ok=True)
open(os.path.join(BIN, "nvidia-smi"), "w").write(STUB)
os.chmod(os.path.join(BIN, "nvidia-smi"), 0o755)
report = {"platform": sys.platform, "python": sys.version.split()[0], "psutil": psutil.__version__,
          "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scenarios": {}}
for fn in SCENARIOS:
    t = time.time()
    report["scenarios"][fn.__name__] = fn()
    report["scenarios"][fn.__name__]["scenario_wall_s"] = time.time() - t
    print(fn.__name__, report["scenarios"][fn.__name__]["pass"], flush=True)
report["all_pass"] = all(v["pass"] for v in report["scenarios"].values())
report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
json.dump(report, open(REPORT, "w"), indent=1)
print(json.dumps({k: v["pass"] for k, v in report["scenarios"].items()}), "all_pass", report["all_pass"])
sys.exit(0 if report["all_pass"] else 1)
