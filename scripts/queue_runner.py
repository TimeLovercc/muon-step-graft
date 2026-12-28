"""Stage runner with a cumulative hard card-hour cap and whole-process-tree shutdown (muon-step-graft Stage 1).

Stage 1 revision (2026-12-27, ar-02f22669 cycle 1, frozen with prereg/stage1_prereg.md): every GPU stage refuses to start unless
sha256 of scripts/*.py equals prereg/frozen_manifest.json; one training job = train -> GSM8K+GSM-Plus eval -> commonsense eval
-> delete the model (kept_model_bytes = 0); run dirs carry the aux lr; phase1 = the sv0 G2 gate (matrix-lr sweeps, aux-lr sweeps,
seeds at the equal-aux and tuned-aux cells), phase2 = the graft arms C, D, E and the seeds the gate fixed; no score is printed
by the runner (numbers stay in files); no job launches if its projected end crosses 04:25 New York, and at 04:40 New York any
running job is killed (exit 9); every exit prints one GPU_RELEASE line.

Readiness fix 2026-12-27 (run 08efad3b) of the d993438b runner, whose per-job cap killed only that job and exited, leaving the
other jobs of the wave (started with start_new_session=True) running as orphans outside the ledger, and which had no cleanup
when it raised (nvidia-smi check=True) or got SIGTERM.

Each job runs under scripts/job_shim.py, which leads its own session on one GPU and runs the job's segments (train, then
GSM8K eval), skipping a segment whose done-marker exists. The runner charges (elapsed wall time x running jobs) to
outputs/ledger.json at every launch, every job end and every POLL_S tick; the ledger is read back on every start and never
reset, so smoke, Stage A, every phase, every restart and every concurrent card count. Every way the runner ends goes through
one shutdown: a stage's exit code, a Python exception, or SIGTERM / SIGINT / SIGHUP (the handler only sets a flag, checked
every second, so cleanup is never interrupted). Shutdown kills every running job's session and tree and every process of
ours carrying this outputs dir's marker (proctree.py: SIGTERM, SIGKILL after 30 s), recounts, charges the time until the
kill finished, empties ledger["running"] and exits. If the runner is SIGKILLed, each shim sees its parent change within
2 s and kills its own session; the next runner start (any mode, or --sweep) kills whatever is still marked and charges each
orphaned job up to its shim's exit record or last heartbeat. A lock on outputs/runner.lock keeps a second runner out.
A STOP file makes the runner launch nothing new and each shim stop at its next segment boundary (train -> eval); the stage
exits 9 and a later run resumes from the done-markers.

python -I queue_runner.py <smoke|stageA|phase1|phase2|readout|full|sweep|guardtest> --base KEY --out OUT --data TRAIN_JSONL --gpus 2,3 --cap_card_h 30
(for guardtest, --data is a JSON list of sleeper jobs written by guard_selftest.py)
Exit codes: 0 done, 3 smoke failed or smoke over its 1.0 card-h budget, 4 cumulative cap reached, 5 job failed or over its
own cap, 6 Stage-A gate failed, projection over cap or Stage A over min(6, 0.2 x cap) card-h, 7 registered gate failed on this
base (the next base of the frozen list needs its own READY) or, in phase 2, C or D left at a grid edge before any seed run, 8 an assigned card's memory.used reached 88,000 MiB, 9 stopped by STOP file,
10 runner exception or signal, 12 a process survived SIGKILL or one of ours still held a card after its job ended.
"""
import argparse
import datetime
import fcntl
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proctree import MARKER, SHIM_POLL_S, job_procs, kill_all, marked_procs, pid_is_marked, session_procs  # noqa: E402
from optim_graft import ARMS, CALIB_STEPS  # noqa: E402
from readout import (AUX_MAIN, FULL_ARMS, SCALE_ARM, auxgrid, best_aux, best_lr, best_tuned_lr, gate_doomed,  # noqa: E402
                     c_tuned_cell, gate_seed_plan, grid, run_dir, tuned_grid)

PY = [sys.executable, "-I"]
TRAIN_CAP_H, EVAL_CAP_H = 3.0, 1.0
SMOKE_STEPS = {"adamw": 20, "muon": 20, "graft_c": 20, "graft_d": 20, "graft_e": 20, "graft_s": CALIB_STEPS + 10}
NY = ZoneInfo("America/New_York")
NO_LAUNCH = (4 * 60 + 25, 7 * 60 + 5)   # New York minutes of the day: no job may be running in [04:25, 07:05)
KILL_AT = 4 * 60 + 40                   # a job still running at 04:40 New York is killed
SMOKE_BUDGET_H = 1.0
STAGE_A_MAX_H, STAGE_A_FRAC = 6.0, 0.20
CARD_MIB_LIMIT = 88000
POLL_S = 10
SIGS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
SIGNAL = {"got": None}


class Halt(Exception):
    def __init__(self, code, msg, **kw):
        super().__init__(msg)
        self.code, self.msg, self.kw = code, msg, kw


def on_signal(signum, frame):
    SIGNAL["got"] = signum


def jsonf(p):
    return json.load(open(p))


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = os.path.abspath(a.out)
        self.logs = os.path.join(self.out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.lock = open(os.path.join(self.out, "runner.lock"), "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # BlockingIOError: another runner holds this outputs dir
        self.path = os.path.join(self.out, "ledger.json")
        if os.path.exists(self.path):
            self.ledger = jsonf(self.path)
        else:
            assert not os.listdir(self.logs), f"ledger.json missing but {self.logs} has logs: refusing to reset the card-hour count"
            self.ledger = {"card_seconds": 0.0, "stage_seconds": {}, "events": [], "max_card_mib": {}, "running": {}, "last_tick": time.time()}
        self.gpus = a.gpus.split(",")
        self.cap_s = a.cap_card_h * 3600
        self.stop = os.path.join(self.out, "STOP")
        self.running = {}
        self.stage = None
        self.budget = None
        self.sweeps = []
        self.est_h = TRAIN_CAP_H  # projected job length for the maintenance-window check; stage A replaces it by measurement

    def save(self):
        json.dump(self.ledger, open(self.path + ".tmp", "w"), indent=1)
        os.replace(self.path + ".tmp", self.path)

    def event(self, msg, **kw):
        self.ledger["events"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": self.stage, "msg": msg, **kw})
        self.save()
        print(msg, kw, flush=True)

    def charge(self, seconds, stage):
        if seconds == 0:
            return
        self.ledger["card_seconds"] += seconds
        if stage not in self.ledger["stage_seconds"]:
            self.ledger["stage_seconds"][stage] = 0.0
        self.ledger["stage_seconds"][stage] += seconds

    def tick(self):
        now = time.time()
        self.charge((now - self.ledger["last_tick"]) * len(self.running), self.stage)
        self.ledger["last_tick"] = now
        self.save()

    def check_signal(self):
        if SIGNAL["got"] is not None:
            raise Halt(10, f"signal {SIGNAL['got']}")

    # ---- crash recovery: runs before anything is launched ----
    def recover_orphans(self):
        """Before anything launches: kill every process carrying this outputs dir's marker (a crashed runner's jobs; pids in
        the old ledger may have been reused, so only marked processes are touched) and charge each job that was running when
        the last runner stopped ticking, up to: now if it was still alive, else its shim's exit record, else its last
        heartbeat + the shim poll interval."""
        alive_sids = set()
        for p in marked_procs(self.out, set()):
            try:
                alive_sids.add(os.getsid(p.pid))
            except ProcessLookupError:
                continue
        killed, survivors = kill_all(lambda: marked_procs(self.out, set()), lambda: marked_procs(self.out, set()))
        t_kill = time.time()
        self.event("marker sweep at start", killed=killed, survivors=survivors, orphaned_jobs=list(self.ledger["running"]))
        for name, r in self.ledger["running"].items():
            if r["sid"] in alive_sids:
                end_t, how = t_kill, "still alive at restart, killed now"
            elif os.path.exists(r["exit"]):
                ex = jsonf(r["exit"])
                end_t, how = ex["t"], f"shim exit record: {ex['reason']}"
            else:
                end_t = (jsonf(r["hb"])["t"] if os.path.exists(r["hb"]) else r["t_start"]) + SHIM_POLL_S
                how = "no exit record: last heartbeat + shim poll interval"
            charged = max(0.0, end_t - self.ledger["last_tick"])
            self.charge(charged, r["stage"])
            self.event("orphan recovered", job=name, how=how, charged_s=charged)
        self.ledger["running"] = {}
        self.ledger["last_tick"] = time.time()
        self.save()
        if survivors:
            raise Halt(12, "a marked process survived SIGKILL at start", survivors=survivors)

    # ---- cards ----
    def card_mib(self):
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True)
        allm = {l.split(",")[0].strip(): int(l.split(",")[1]) for l in q.stdout.strip().splitlines()}
        return {g: allm[g] for g in self.gpus}

    def card_apps(self):
        apps = []
        for g in self.gpus:
            q = subprocess.run(["nvidia-smi", "-i", g, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True)
            for l in q.stdout.strip().splitlines():
                pid, mib = (int(x) for x in l.split(","))
                apps.append({"gpu": g, "pid": pid, "mib": mib, "ours": pid_is_marked(pid, self.out)})
        return apps

    def launch_ok(self):
        now = time.time()
        for k in range(0, int(self.est_h * 60) + 5, 5):
            lt = datetime.datetime.fromtimestamp(now + 60 * k, NY)
            if NO_LAUNCH[0] <= lt.hour * 60 + lt.minute < NO_LAUNCH[1]:
                return False
        return True

    def check_limits(self):
        lt = datetime.datetime.now(NY)
        if self.running and KILL_AT <= lt.hour * 60 + lt.minute < NO_LAUNCH[1]:
            raise Halt(9, "04:40 New York with jobs running: every job tree is killed (maintenance window)")
        mib = self.card_mib()
        for g, v in mib.items():
            self.ledger["max_card_mib"][g] = max(self.ledger["max_card_mib"][g], v) if g in self.ledger["max_card_mib"] else v
        self.save()
        over = {g: v for g, v in mib.items() if v >= CARD_MIB_LIMIT}
        if over:
            raise Halt(8, "card memory.used reached 88,000 MiB; every job tree is killed", cards=over)
        if self.ledger["card_seconds"] >= self.cap_s:
            raise Halt(4, "CAP_STOP: cumulative card-hour cap reached; every job tree is killed (gate unread if in phase 1)",
                       card_h=self.ledger["card_seconds"] / 3600)
        if self.budget is not None and self.ledger["stage_seconds"][self.stage] >= self.budget[0]:
            raise Halt(self.budget[1], f"{self.stage} over its budget of {self.budget[0] / 3600:.2f} card-h",
                       stage_card_h=self.ledger["stage_seconds"][self.stage] / 3600)

    # ---- jobs ----
    def launch(self, job, gpu):
        lid = f"{job['name']}.{time.time_ns()}"
        files = {k: os.path.join(self.logs, f"{lid}.{k}.json") for k in ("spec", "hb", "exit")}
        json.dump({"name": job["name"], "segments": job["segments"], "cap_s": job["cap_h"] * 3600, "stop_file": self.stop,
                   "hb": files["hb"], "exit": files["exit"]}, open(files["spec"], "w"), indent=1)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **{MARKER: self.out})
        logf = open(os.path.join(self.logs, job["name"] + ".log"), "a")
        signal.pthread_sigmask(signal.SIG_BLOCK, SIGS)
        p = subprocess.Popen(PY + [f"{HERE}/job_shim.py", files["spec"]], env=env, stdout=logf, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.tick()
        t0 = time.time()
        self.running[job["name"]] = {"p": p, "job": job, "gpu": gpu, "t0": t0, "sid": p.pid}
        self.ledger["running"][job["name"]] = {"sid": p.pid, "gpu": gpu, "t_start": t0, "stage": self.stage, **files}
        self.save()
        signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGS)
        self.event("start", job=job["name"], gpu=gpu, pid=p.pid)

    def end_job(self, name):
        self.tick()
        r = self.running.pop(name)
        del self.ledger["running"][name]
        leftovers = lambda: session_procs(r["sid"], set())  # the shim is reaped (its pid may be reused): session members only
        killed, survivors = kill_all(leftovers, leftovers)
        self.sweeps.append({"job": name, "leftovers_killed": killed, "survivors": survivors})
        self.save()
        if survivors:
            raise Halt(12, "job left processes that survived SIGKILL", job=name, survivors=survivors)
        return r

    def run_wave(self, jobs):
        pending = [j for j in jobs if not os.path.exists(j["done"])]
        free = list(self.gpus)
        while pending or self.running:
            self.check_signal()
            while pending and free and not os.path.exists(self.stop) and self.launch_ok():
                self.launch(pending.pop(0), free.pop(0))
            if not self.running:
                why = "STOP file present" if os.path.exists(self.stop) else "maintenance window ahead (projected end past 04:25 New York)"
                raise Halt(9, f"{why}, nothing running", pending=[j["name"] for j in pending])
            for _ in range(POLL_S):
                if SIGNAL["got"] is not None:
                    break
                time.sleep(1)
            self.tick()
            self.check_signal()
            self.check_limits()
            for name in list(self.running):
                r = self.running[name]
                rc = r["p"].poll()
                if rc is None:
                    if time.time() - r["t0"] > r["job"]["cap_h"] * 3600:
                        raise Halt(5, "job over its own cap; every job tree is killed", job=name)
                    continue
                self.end_job(name)
                free.append(r["gpu"])
                job = r["job"]
                if rc == 9:
                    pending.insert(0, job)
                    self.event("yielded at a segment boundary (STOP)", job=name)
                elif rc == 5 and "dir" in job and os.path.exists(f"{job['dir']}/diverged.json"):
                    mark_diverged(job)
                    self.event("diverged (scored 0 by the registration)", job=name)
                elif rc == 124:
                    raise Halt(5, "job over its own cap (shim); every job tree is killed", job=name)
                elif rc not in job["accept_rc"] or not os.path.exists(job["done"]):
                    raise Halt(3 if job["smoke"] else 5, "job failed; every job tree is killed", job=name, rc=rc)
                else:
                    self.event("done", job=name, rc=rc, wall_h=(time.time() - r["t0"]) / 3600)
        killed, survivors = kill_all(lambda: marked_procs(self.out, set()), lambda: marked_procs(self.out, set()))
        apps = self.card_apps()
        ours = [x for x in apps if x["ours"]]
        self.event("wave end: marker sweep and card release check", killed=killed, survivors=survivors, card_apps=apps)
        if survivors or ours:
            raise Halt(12, "a process of ours survived or still holds a card after the wave", survivors=survivors, card_apps=ours)

    def begin(self, stage, budget):
        self.stage, self.budget = stage, budget
        if stage not in self.ledger["stage_seconds"]:
            self.ledger["stage_seconds"][stage] = 0.0
        self.event("stage begin", card_h=self.ledger["card_seconds"] / 3600, stage_card_h=self.ledger["stage_seconds"][stage],
                   budget_card_h=None if budget is None else budget[0] / 3600)
        self.check_signal()
        if self.ledger["card_seconds"] >= self.cap_s:
            raise Halt(4, "CAP_STOP: cumulative card-hour cap already reached; nothing launched", card_h=self.ledger["card_seconds"] / 3600)
        if budget is not None and self.ledger["stage_seconds"][stage] >= budget[0]:
            raise Halt(budget[1], f"{stage} budget already used; nothing launched")

    def shutdown(self, halt):
        """Every exit. Running shims are still unreaped children, so their pids (= session ids) cannot have been reused when
        the kill starts: kill every job's session and tree and every marked process at once (one 30 s grace in total),
        then recount the jobs' sessions and the marked processes."""
        sids = [r["sid"] for r in self.running.values()]

        def collect():
            procs = {p.pid: p for sid in sids for p in job_procs(sid, sid, set())}
            procs.update({p.pid: p for p in marked_procs(self.out, set())})
            return list(procs.values())

        def recount():
            procs = {p.pid: p for sid in sids for p in session_procs(sid, set())}
            procs.update({p.pid: p for p in marked_procs(self.out, set())})
            return list(procs.values())

        killed, survivors = kill_all(collect, recount)
        self.tick()  # charges the kill time with the running count it had
        self.running.clear()
        self.ledger["running"] = {}
        code = 12 if survivors else halt.code
        apps, q_rc = release_query(self.gpus, self.out)
        if apps:
            code = 12
        print(f"GPU_RELEASE gpus={','.join(self.gpus)} our_compute_apps={len(apps)} query_rc={q_rc} survivors={len(survivors)} code={code}",
              flush=True)
        self.save()
        self.event(halt.msg, code=code, killed=killed, survivors=survivors, card_h=self.ledger["card_seconds"] / 3600,
                   stage_card_h={k: v / 3600 for k, v in self.ledger["stage_seconds"].items()}, detail=halt.kw)
        sys.exit(code)


def mark_diverged(job):
    """Registered: a diverged run is never selected and scores nothing (readout.diverged); it saved no model."""
    assert not os.path.exists(f"{job['dir']}/model"), job["dir"]
    json.dump({"diverged": True, "bytes_freed": 0}, open(job["done"], "w"))


def train_job(R, arm, lr, aux, seed, smoke):
    d = run_dir(R.out, arm, lr, aux, seed) + ("_smoke" if smoke else "")
    train = PY + [f"{HERE}/train.py", "--base", R.a.base, "--arm", arm, "--lr", f"{lr:g}", "--aux_lr", f"{aux:g}", "--seed", str(seed),
                  "--matrix_wd", "0", "--data", R.a.data, "--out", d]  # Stage 1: no matrix weight decay (explicit since stage2-dev)
    if smoke:
        segs = [[train + ["--max_steps", str(SMOKE_STEPS[arm]), "--smoke"], f"{d}/smoke_report.json"]]
    else:
        segs = [[train, f"{d}/train_summary.json"],
                [PY + [f"{HERE}/eval_gsm8k.py", f"{d}/model", f"{d}/gsm8k"], f"{d}/gsm8k/gsm8k_summary.json"],
                [PY + [f"{HERE}/eval_commonsense.py", f"{d}/model", f"{d}/cs"], f"{d}/cs/commonsense_summary.json"],
                [PY + [f"{HERE}/drop_model.py", d], f"{d}/model_dropped.json"]]
    return {"name": os.path.basename(d), "segments": segs, "done": segs[-1][1], "cap_h": TRAIN_CAP_H, "dir": d,
            "accept_rc": (0, 3) if smoke else (0,), "smoke": smoke}


def eval_job(script, model, out_dir, name, summary, extra):
    return {"name": name, "segments": [[PY + [f"{HERE}/{script}", model, out_dir, *extra], f"{out_dir}/{summary}"]],
            "done": f"{out_dir}/{summary}", "cap_h": EVAL_CAP_H, "accept_rc": (0,), "smoke": "smoke" in name}


def gsm_job(model, out_dir, name, extra=()):
    return eval_job("eval_gsm8k.py", model, out_dir, name, "gsm8k_summary.json", extra)


def cs_job(model, out_dir, name, extra=()):
    return eval_job("eval_commonsense.py", model, out_dir, name, "commonsense_summary.json", extra)


def settle(R, plan):
    """Run the cells plan() names until plan() names no unfinished cell (grids extend themselves from finished DEV scores)."""
    while True:
        jobs = [train_job(R, arm, lr, aux, seed, smoke=False) for arm, lr, aux, seed in plan()]
        if all(os.path.exists(j["done"]) for j in jobs):
            return
        R.run_wave(jobs)


def stage_smoke(R):
    R.begin("smoke", (SMOKE_BUDGET_H * 3600, 3))
    R.gpus = R.gpus[:1]  # one card, jobs in sequence
    for d in glob.glob(f"{R.out}/runs/*_smoke") + [f"{R.out}/smoke"]:  # a smoke always reruns; its card time stays in the ledger
        shutil.rmtree(d, ignore_errors=True)
    base = os.environ["BASE_MODEL_DIR"]
    mid = {"adamw": 2e-5, "muon": 5e-5, "graft_c": 2e-5, "graft_d": 5e-5, "graft_e": 2e-5, "graft_s": 2e-5}
    jobs = [train_job(R, arm, mid[arm], AUX_MAIN, 0, smoke=True) for arm in ARMS]  # all six arms, S included (prereg section 8)
    hz = run_dir(R.out, "adamw", mid["adamw"], AUX_MAIN, 0) + "_horizon_smoke"  # sv0 R1: a job's whole horizon on the run dir
    hz_train = PY + [f"{HERE}/train.py", "--base", R.a.base, "--arm", "adamw", "--lr", f"{mid['adamw']:g}", "--aux_lr", f"{AUX_MAIN:g}",
                     "--seed", "0", "--matrix_wd", "0", "--data", R.a.data, "--out", hz, "--max_steps", "20"]
    hz_segs = [[hz_train, f"{hz}/train_summary.json"],
               [PY + [f"{HERE}/eval_gsm8k.py", f"{hz}/model", f"{hz}/gsm8k", "--limit", "2"], f"{hz}/gsm8k/gsm8k_summary.json"],
               [PY + [f"{HERE}/eval_commonsense.py", f"{hz}/model", f"{hz}/cs", "--limit", "5"], f"{hz}/cs/commonsense_summary.json"],
               [PY + [f"{HERE}/drop_model.py", hz], f"{hz}/model_dropped.json"]]
    horizon = {"name": os.path.basename(hz), "segments": hz_segs, "done": hz_segs[-1][1], "cap_h": TRAIN_CAP_H, "dir": hz,
               "accept_rc": (0,), "smoke": True}
    jobs += [gsm_job(base, f"{R.out}/smoke/base_gsm8k", "base_gsm8k_smoke", ("--limit", "8")),
             cs_job(base, f"{R.out}/smoke/base_cs", "base_cs_smoke", ("--limit", "20"))]
    R.run_wave(jobs + [horizon])
    keys = ("smoke_pass", "mechanism_ok", "min_frac_elements_changed", "params_not_moved", "max_mem_reserved_mib", "wall_s")
    reports = {j["name"]: {k: jsonf(j["done"])[k] for k in keys} for j in jobs[:len(ARMS)]}
    g = jsonf(f"{R.out}/smoke/base_gsm8k/gsm8k_summary.json")
    c = jsonf(f"{R.out}/smoke/base_cs/commonsense_summary.json")
    s_dir = run_dir(R.out, "graft_s", mid["graft_s"], AUX_MAIN, 0) + "_smoke"
    gate = {"arms": reports,
            "arms_pass": all(r["smoke_pass"] for r in reports.values()),
            "graft_s_froze_multipliers": os.path.exists(f"{s_dir}/static_mult.json"),
            "horizon_ok": (jsonf(f"{hz}/gsm8k/gsm8k_summary.json")["n"] == 16 and
                           all(t["n"] == 5 for t in jsonf(f"{hz}/cs/commonsense_summary.json")["tasks"].values()) and
                           jsonf(f"{hz}/model_dropped.json")["bytes_freed"] > 0 and not os.path.exists(f"{hz}/model")),
            "horizon_train_max_mem_reserved_mib": jsonf(f"{hz}/train_summary.json")["max_mem_reserved_mib"],
            "base_gsm_items_64": g["n"] == 64,
            "base_cs_n_20_each": all(t["n"] == 20 for t in c["tasks"].values()),
            "base_cs_max_mem_reserved_mib": c["max_mem_reserved_mib"],
            "card_max_mib": {k: R.ledger["max_card_mib"][k] for k in R.gpus},
            "card_below_88000": all(R.ledger["max_card_mib"][k] < CARD_MIB_LIMIT for k in R.gpus),
            "job_sweeps": R.sweeps,
            "no_survivors": all(not s["survivors"] for s in R.sweeps),
            "ledger_running_empty": R.ledger["running"] == {},
            "smoke_card_h": R.ledger["stage_seconds"]["smoke"] / 3600,
            "train_s_per_step": {n: r["wall_s"] / SMOKE_STEPS[n.split("_lr")[0]] for n, r in reports.items()}}
    gate["ok"] = all(gate[k] for k in ("arms_pass", "graft_s_froze_multipliers", "horizon_ok", "base_gsm_items_64", "base_cs_n_20_each",
                                       "card_below_88000", "no_survivors", "ledger_running_empty"))
    json.dump(gate, open(f"{R.out}/smoke_gate.json", "w"), indent=1)
    R.event("smoke gate", ok=gate["ok"])
    if not gate["ok"]:
        raise Halt(3, "smoke gate failed")


def stage_a(R):
    R.begin("stageA", (min(STAGE_A_MAX_H, STAGE_A_FRAC * R.a.cap_card_h) * 3600, 6))
    if not (os.path.exists(f"{R.out}/smoke_gate.json") and jsonf(f"{R.out}/smoke_gate.json")["ok"]):
        raise Halt(6, "the smoke gate has not passed; Stage A not started")
    base = os.environ["BASE_MODEL_DIR"]
    cells = [("adamw", 2e-5), ("muon", 5e-5)]
    jobs = [gsm_job(base, f"{R.out}/base/gsm8k", "base_gsm8k"), cs_job(base, f"{R.out}/base/cs", "base_cs")]
    jobs += [train_job(R, arm, lr, AUX_MAIN, 0, smoke=False) for arm, lr in cells]
    R.run_wave(jobs)
    dirs = [run_dir(R.out, arm, lr, AUX_MAIN, 0) for arm, lr in cells]
    runs = [jsonf(f"{d}/gsm8k/gsm8k_summary.json") for d in dirs]
    samples = {os.path.basename(d): [json.loads(l) for l in open(f"{d}/gsm8k/gsm8k_records.jsonl")][:8] for d in dirs}
    samples["base"] = [json.loads(l) for l in open(f"{R.out}/base/gsm8k/gsm8k_records.jsonl")][:8]
    json.dump(samples, open(f"{R.out}/stageA_samples.json", "w"), indent=1)
    seg_s = [jsonf(f"{d}/train_summary.json")["process_s"] + jsonf(f"{d}/gsm8k/gsm8k_summary.json")["wall_s"]
             + jsonf(f"{d}/cs/commonsense_summary.json")["wall_s"] for d in dirs]  # each segment's own clock: pauses never count
    t_job = max(seg_s) / 3600 + 0.05
    R.est_h = 1.2 * t_job
    phase1_jobs = 8 + 6 + 4 + 8  # path without extensions: rest of both matrix grids, 3 new aux runs per arm, 2 alternation runs
    # per arm, seeds 1-2 at 2 cells x 2 arms; every extension (at most 2 + 2 + 2 runs, and the gate's seeds 3-4 at 4 cells) is
    # bounded by the ledger cap instead
    gate = {"base_gsm_items": jsonf(f"{R.out}/base/gsm8k/gsm8k_summary.json")["n"] == 8 * 1319,
            "runs_parse_ge_0.95": all(r["parse_rate_strict"] >= 0.95 for r in runs),
            "runs_gsm8k_acc_ge_0.30": all(r["acc_strict_gsm8k"] >= 0.30 for r in runs),
            "runs_truncated_le_0.05": all(r["truncated_rate"] <= 0.05 for r in runs),
            "base_cs_counts": jsonf(f"{R.out}/base/cs/commonsense_summary.json")["tasks"] is not None,
            "t_job_card_h": t_job, "est_h": R.est_h}
    gate["projection_phase1_card_h"] = R.ledger["card_seconds"] / 3600 + phase1_jobs * t_job
    gate["projection_within_cap"] = gate["projection_phase1_card_h"] <= R.a.cap_card_h
    gate["stageA_card_h"] = R.ledger["stage_seconds"]["stageA"] / 3600
    gate["ok"] = all(v for k, v in gate.items() if k.startswith(("base_gsm", "runs_", "base_cs", "projection_within")))
    json.dump(gate, open(f"{R.out}/stageA_gate.json", "w"), indent=1)
    R.event("Stage-A ruler gate", ok=gate["ok"], t_job_card_h=t_job)  # no score in the event log; numbers stay in the file
    if not gate["ok"]:
        raise Halt(6, "Stage-A ruler gate failed")


def restore_est(R):
    if os.path.exists(f"{R.out}/stageA_gate.json"):
        R.est_h = jsonf(f"{R.out}/stageA_gate.json")["est_h"]


def phase1(R):
    R.begin("phase1", None)
    if not (os.path.exists(f"{R.out}/stageA_gate.json") and jsonf(f"{R.out}/stageA_gate.json")["ok"]):
        raise Halt(6, "the Stage-A gate has not passed; phase 1 not started")
    restore_est(R)
    gate_arms = ("adamw", "muon")

    def doomed(after):
        if gate_doomed(R.out, after):
            R.event("SEARCH_INCOMPLETE: DEV-best at a grid edge after its extension", after=after)
            raise Halt(7, "SEARCH_INCOMPLETE: registered gate cannot pass on this base (grid edge); nothing more is launched; report to sv0")

    def cells():
        return sorted({(arm, best_lr(R.out, arm)[0], AUX_MAIN) for arm in gate_arms} |
                      {(arm, best_tuned_lr(R.out, arm)[0], best_aux(R.out, arm)[0]) for arm in gate_arms})

    def gate_readout(seeds):
        rc = subprocess.run(PY + [f"{HERE}/readout.py", R.out, "gate", "--seeds", seeds], stdout=subprocess.DEVNULL).returncode
        assert rc == 0, rc

    settle(R, lambda: [(arm, lr, AUX_MAIN, 0) for arm in gate_arms for lr in grid(R.out, arm)])
    doomed("matrix")
    settle(R, lambda: [(arm, best_lr(R.out, arm)[0], aux, 0) for arm in gate_arms for aux in auxgrid(R.out, arm)])
    doomed("aux")
    settle(R, lambda: [(arm, lr, best_aux(R.out, arm)[0], 0) for arm in gate_arms for lr in tuned_grid(R.out, arm)])
    doomed("tuned")
    settle(R, lambda: [(arm, lr, aux, s) for arm, lr, aux in cells() for s in (1, 2)])
    gate_readout("0,1,2")
    if jsonf(f"{R.out}/gate.json")["extension_needed"]:
        R.event("registered gate extension: seeds 3-4 at the four gate cells")
        settle(R, lambda: [(arm, lr, aux, s) for arm, lr, aux in cells() for s in (3, 4)])
        gate_readout("0,1,2,3,4")
    g = jsonf(f"{R.out}/gate.json")
    R.event("registered gate (G2 StartCheck)", passed=g["pass"], cause=g["cause"])
    if not g["pass"]:
        raise Halt(7, f"{g['cause']}: registered gate failed on this base; no graft runs here; report to sv0 before any next base")


def phase2(R):
    """Graft-arm sweeps (seed 0), then seeds 1..n-1 for every arm whose search finished inside its grid and for the gate's
    tuned cells when they differ from its equal-aux cells (cycle 3), plus C at B_tuned's aux lr, seeds 0..n-1 (cycle 4). If C or D ends its search at a grid edge (or with no
    non-diverged run), the primary verdict can only be inconclusive: exit 7 before any seed run (registered early stop)."""
    R.begin("phase2", None)
    g = jsonf(f"{R.out}/gate.json")
    assert g["pass"]
    restore_est(R)
    plan = gate_seed_plan(g)
    n = plan["n_seeds"]
    settle(R, lambda: [(arm, lr, AUX_MAIN, 0) for arm in SCALE_ARM for lr in grid(R.out, arm)])
    complete = {arm: not best_lr(R.out, arm)[2] for arm in SCALE_ARM}
    cells = [tuple(g["cells"][k]) for k in ("A_eq", "B_eq", "A_tuned", "B_tuned")]
    tuned = [c for c in cells[2:] if c not in cells[:2]]
    c_tuned = ([c_tuned_cell(g, best_lr(R.out, "graft_c")[0])]
               if tuned and complete["graft_c"] and g["cells"]["B_tuned"][2] != AUX_MAIN else [])  # else it is C's own cell
    json.dump({**plan, "graft_search_complete": complete, "tuned_cells_trained": tuned, "c_at_b_tuned_aux": c_tuned},
              open(f"{R.out}/phase2_plan.json", "w"), indent=1)
    if not (complete["graft_c"] and complete["graft_d"]):
        R.event("SEARCH_INCOMPLETE_PHASE2: C or D DEV-best at a grid edge after its extension", complete=complete)
        raise Halt(7, "SEARCH_INCOMPLETE_PHASE2: the primary verdict cannot be decisive on this base; no seed runs; report to sv0")
    arms = [a for a in FULL_ARMS if a not in SCALE_ARM or complete[a]]
    settle(R, lambda: list(dict.fromkeys([(arm, best_lr(R.out, arm)[0], AUX_MAIN, s) for arm in arms for s in range(1, n)] +
                                         [(arm, lr, aux, s) for arm, lr, aux in tuned for s in range(1, n)] +
                                         [(arm, lr, aux, s) for arm, lr, aux in c_tuned for s in range(n)])))
    readout(R)


def readout(R):
    R.begin("readout", None)
    n = gate_seed_plan(jsonf(f"{R.out}/gate.json"))["n_seeds"]
    seeds = ",".join(str(s) for s in range(n))
    rc = subprocess.run(PY + [f"{HERE}/readout.py", R.out, "full", "--seeds", seeds], stdout=subprocess.DEVNULL).returncode
    rc_p = subprocess.run(PY + [f"{HERE}/readout.py", R.out, "pareto"], stdout=subprocess.DEVNULL).returncode
    R.event("readout written", rc=rc, rc_pareto=rc_p)
    if rc != 0 or rc_p != 0:
        raise Halt(rc or rc_p, "readout.py failed")


def guardtest(R):
    """Sleeper jobs from guard_selftest.py through the same launch / tick / kill path (no model, no GPU)."""
    R.begin("guardtest", None)
    R.run_wave(jsonf(R.a.data))


STAGES = {"smoke": [stage_smoke], "stageA": [stage_a], "phase1": [phase1], "phase2": [phase2], "readout": [readout],
          "full": [stage_a, phase1, phase2, readout], "sweep": [], "guardtest": [guardtest]}


def release_query(gpus, out):
    """Our compute apps on the assigned cards at exit. Never raises: the GPU_RELEASE line must always print (query_rc != 0 says
    the query itself failed)."""
    q = subprocess.run(["nvidia-smi", "-i", ",".join(gpus), "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True)
    pids = [int(x) for x in q.stdout.split()] if q.returncode == 0 else []
    return [p for p in pids if pid_is_marked(p, out)], q.returncode


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_frozen(a):
    """GPU stages run only the frozen, committed state: every scripts/*.py, the launcher, uv.lock and the training data must match
    prereg/frozen_manifest.json, the manifest must be committed, and the tracked tree must be clean."""
    root = os.path.dirname(HERE)
    man = jsonf(os.path.join(root, "prereg", "frozen_manifest.json"))
    assert scripts_sha() == man["scripts_sha"], ("scripts differ from the frozen manifest", scripts_sha(), man["scripts_sha"])
    assert {os.path.basename(f): file_sha(f) for f in glob.glob(os.path.join(HERE, "*.py"))} == man["file_sha"]
    assert file_sha(os.path.join(root, "bash", "run_stage1.sh")) == man["launcher_sha"], "launcher differs from the manifest"
    assert file_sha(os.path.join(root, "uv.lock")) == man["uv_lock_sha"], "uv.lock differs from the manifest"
    assert file_sha(a.data) == man["data_sha"], "training data differs from the manifest"
    assert a.base == man["base"], (a.base, man["base"])
    git = ["git", "-C", root]
    assert subprocess.run(git + ["ls-files", "--error-unmatch", "prereg/frozen_manifest.json"], capture_output=True).returncode == 0, \
        "frozen_manifest.json is not committed"
    assert subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "scripts", "bash", "prereg", "pyproject.toml", "uv.lock"]).returncode == 0, \
        "uncommitted changes in the frozen tree"
    for f in glob.glob(os.path.join(a.out, "runs", "*", "train_summary.json")) + glob.glob(os.path.join(a.out, "runs", "*", "diverged.json")):
        assert jsonf(f)["code_sha"] == man["code_sha"], ("an existing run was made by other code; refusing to resume over it", f)


def scripts_sha():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        h.update(os.path.basename(f).encode() + b"\0" + open(f, "rb").read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--cap_card_h", required=True, type=float)
    a = ap.parse_args()
    for s in SIGS:
        signal.signal(s, on_signal)
    if a.stage not in ("guardtest", "sweep"):
        check_frozen(a)
    R = Runner(a)
    halt = Halt(10, "runner ended without a recorded reason")
    try:
        R.recover_orphans()
        for fn in STAGES[a.stage]:
            fn(R)
        halt = Halt(0, "stage finished", stage_arg=a.stage)
    except Halt as h:
        halt = h
    except BaseException as e:
        halt = Halt(10, "runner exception; every job tree is killed", error=repr(e), traceback=traceback.format_exc())
    R.shutdown(halt)


if __name__ == "__main__":
    main()
