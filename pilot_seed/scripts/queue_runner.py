"""Stage runner with a cumulative hard card-hour cap and whole-process-tree shutdown (card 3b2053b1).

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

python -I queue_runner.py <smoke|stageA|phase1|phase2|readout|full|sweep|guardtest> --out OUT --data TRAIN_JSONL --gpus 0,1 --cap_card_h 30
(for guardtest, --data is a JSON list of sleeper jobs written by guard_selftest.py)
Exit codes: 0 done, 3 smoke failed or smoke over its 1.0 card-h budget, 4 cumulative cap reached, 5 job failed or over its
own cap, 6 Stage-A gate failed, projection over cap or Stage A over min(6, 0.2 x cap) card-h, 7 registered gap gate failed
(Llama 2-7B fallback needs its own READY), 8 an assigned card's memory.used reached 88,000 MiB, 9 stopped by STOP file,
10 runner exception or signal, 12 a process survived SIGKILL or one of ours still held a card after its job ended.
"""
import argparse
import fcntl
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proctree import MARKER, SHIM_POLL_S, job_procs, kill_all, marked_procs, pid_is_marked, session_procs  # noqa: E402
from readout import GRID, SEEDS, best_lr, run_dir  # noqa: E402

PY = [sys.executable, "-I"]
TRAIN_CAP_H, EVAL_CAP_H = 2.5, 1.0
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

    def check_limits(self):
        mib = self.card_mib()
        for g, v in mib.items():
            self.ledger["max_card_mib"][g] = max(self.ledger["max_card_mib"][g], v) if g in self.ledger["max_card_mib"] else v
        self.save()
        over = {g: v for g, v in mib.items() if v >= CARD_MIB_LIMIT}
        if over:
            raise Halt(8, "card memory.used reached 88,000 MiB; every job tree is killed", cards=over)
        if self.ledger["card_seconds"] >= self.cap_s:
            raise Halt(4, "cumulative card-hour cap reached; every job tree is killed", card_h=self.ledger["card_seconds"] / 3600)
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
            while pending and free and not os.path.exists(self.stop):
                self.launch(pending.pop(0), free.pop(0))
            if not self.running:
                raise Halt(9, "STOP file present, nothing running", pending=[j["name"] for j in pending])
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
            raise Halt(4, "cumulative card-hour cap already reached; nothing launched", card_h=self.ledger["card_seconds"] / 3600)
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
        self.save()
        self.event(halt.msg, code=code, killed=killed, survivors=survivors, card_h=self.ledger["card_seconds"] / 3600,
                   stage_card_h={k: v / 3600 for k, v in self.ledger["stage_seconds"].items()}, detail=halt.kw)
        sys.exit(code)


def mark_diverged(job):
    """Registered: a diverged run scores 0 on GSM8K (all items wrong, unparsed)."""
    os.makedirs(f"{job['dir']}/gsm8k", exist_ok=True)
    with open(f"{job['dir']}/gsm8k/gsm8k_records.jsonl", "w") as f:
        for i in range(1319):
            f.write(json.dumps({"idx": i, "correct_strict": False, "correct_flex": False, "parsed_strict": False, "output": ""}) + "\n")
    json.dump({"diverged": True, "acc_strict": 0.0}, open(job["done"], "w"))


def train_job(R, arm, lr, seed, smoke):
    d = run_dir(R.out, arm, lr, seed) + ("_smoke" if smoke else "")
    train = PY + [f"{HERE}/train.py", "--arm", arm, "--lr", f"{lr:g}", "--seed", str(seed), "--data", R.a.data, "--out", d]
    if smoke:
        segs = [[train + ["--max_steps", "20", "--smoke"], f"{d}/smoke_report.json"]]
    else:
        segs = [[train, f"{d}/train_summary.json"], [PY + [f"{HERE}/eval_gsm8k.py", f"{d}/model", f"{d}/gsm8k"], f"{d}/gsm8k/gsm8k_summary.json"]]
    return {"name": os.path.basename(d), "segments": segs, "done": segs[-1][1], "cap_h": TRAIN_CAP_H, "dir": d,
            "accept_rc": (0, 3) if smoke else (0,), "smoke": smoke}


def eval_job(script, model, out_dir, name, summary, extra):
    return {"name": name, "segments": [[PY + [f"{HERE}/{script}", model, out_dir, *extra], f"{out_dir}/{summary}"]],
            "done": f"{out_dir}/{summary}", "cap_h": EVAL_CAP_H, "accept_rc": (0,), "smoke": "smoke" in name}


def gsm_job(model, out_dir, name, extra=()):
    return eval_job("eval_gsm8k.py", model, out_dir, name, "gsm8k_summary.json", extra)


def cs_job(model, out_dir, name, extra=()):
    return eval_job("eval_commonsense.py", model, out_dir, name, "commonsense_summary.json", extra)


def stage_smoke(R):
    R.begin("smoke", (SMOKE_BUDGET_H * 3600, 3))
    R.gpus = R.gpus[:1]  # one card, jobs in sequence
    for d in glob.glob(f"{R.out}/runs/*_smoke") + [f"{R.out}/smoke"]:  # a smoke always reruns; its card time stays in the ledger
        shutil.rmtree(d, ignore_errors=True)
    base = os.environ["BASE_MODEL_DIR"]
    jobs = [train_job(R, arm, GRID[arm][2], 0, smoke=True) for arm in GRID]
    jobs += [gsm_job(base, f"{R.out}/smoke/base_gsm8k", "base_gsm8k_smoke", ("--limit", "8")),
             cs_job(base, f"{R.out}/smoke/base_cs", "base_cs_smoke", ("--limit", "20"))]
    R.run_wave(jobs)
    keys = ("smoke_pass", "mechanism_ok", "min_frac_elements_changed", "params_not_moved", "max_mem_reserved_mib", "wall_s")
    reports = {j["name"]: {k: jsonf(j["done"])[k] for k in keys} for j in jobs[:4]}
    g = jsonf(f"{R.out}/smoke/base_gsm8k/gsm8k_summary.json")
    c = jsonf(f"{R.out}/smoke/base_cs/commonsense_summary.json")
    gate = {"arms": reports,
            "arms_pass": all(r["smoke_pass"] for r in reports.values()),
            "base_gsm8k_n_8": g["n"] == 8,
            "base_cs_n_20_each": all(t["n"] == 20 for t in c["tasks"].values()),
            "base_cs_max_mem_reserved_mib": c["max_mem_reserved_mib"],
            "card_max_mib": {k: R.ledger["max_card_mib"][k] for k in R.gpus},
            "card_below_88000": all(R.ledger["max_card_mib"][k] < CARD_MIB_LIMIT for k in R.gpus),
            "job_sweeps": R.sweeps,
            "no_survivors": all(not s["survivors"] for s in R.sweeps),
            "ledger_running_empty": R.ledger["running"] == {},
            "smoke_card_h": R.ledger["stage_seconds"]["smoke"] / 3600,
            "train_s_per_step_after_step1": {n: r["wall_s"] / 20 for n, r in reports.items()}}
    gate["ok"] = all(gate[k] for k in ("arms_pass", "base_gsm8k_n_8", "base_cs_n_20_each", "card_below_88000", "no_survivors",
                                       "ledger_running_empty"))
    json.dump(gate, open(f"{R.out}/smoke_gate.json", "w"), indent=1)
    R.event("smoke gate", ok=gate["ok"])
    if not gate["ok"]:
        raise Halt(3, "smoke gate failed")


def stage_a(R):
    R.begin("stageA", (min(STAGE_A_MAX_H, STAGE_A_FRAC * R.a.cap_card_h) * 3600, 6))
    if not (os.path.exists(f"{R.out}/smoke_gate.json") and jsonf(f"{R.out}/smoke_gate.json")["ok"]):
        raise Halt(6, "the smoke gate has not passed; Stage A not started")
    base = os.environ["BASE_MODEL_DIR"]
    jobs = [gsm_job(base, f"{R.out}/base/gsm8k", "base_gsm8k"), cs_job(base, f"{R.out}/base/cs", "base_cs"),
            train_job(R, "adamw", 2e-5, 0, smoke=False), train_job(R, "muon", 5e-5, 0, smoke=False)]
    R.run_wave(jobs)
    base_g = jsonf(f"{R.out}/base/gsm8k/gsm8k_summary.json")
    runs = {n: jsonf(f"{run_dir(R.out, arm, lr, 0)}/gsm8k/gsm8k_summary.json") for n, arm, lr in [("A", "adamw", 2e-5), ("B", "muon", 5e-5)]}
    samples = {}
    for name, path in [("base", f"{R.out}/base/gsm8k"), ("A", f"{run_dir(R.out, 'adamw', 2e-5, 0)}/gsm8k"), ("B", f"{run_dir(R.out, 'muon', 5e-5, 0)}/gsm8k")]:
        samples[name] = [json.loads(l) for l in open(f"{path}/gsm8k_records.jsonl")][:5]
    json.dump(samples, open(f"{R.out}/stageA_samples.json", "w"), indent=1)
    gate = {"base_n_1319": base_g["n"] == 1319,
            "runs_parse_ge_0.95": all(r["parse_rate_strict"] >= 0.95 for r in runs.values()),
            "runs_acc_ge_0.40": all(r["acc_strict"] >= 0.40 for r in runs.values()),
            "runs_truncated_le_0.05": all(r["truncated_rate"] <= 0.05 for r in runs.values()),
            "base_cs_counts": jsonf(f"{R.out}/base/cs/commonsense_summary.json")["tasks"] is not None}
    tA = jsonf(f"{run_dir(R.out, 'adamw', 2e-5, 0)}/train_summary.json")["wall_s"] / 3600 + 0.08
    tB = jsonf(f"{run_dir(R.out, 'muon', 5e-5, 0)}/train_summary.json")["wall_s"] / 3600 + 0.08
    remaining = 6 * tA + 6 * tB + 7 * 1.05 * tB + 7 * 1.05 * tB + 12 * 0.15
    proj = R.ledger["card_seconds"] / 3600 + remaining
    gate["projection_card_h"] = proj
    gate["projection_within_cap"] = proj <= R.a.cap_card_h
    gate["stageA_card_h"] = R.ledger["stage_seconds"]["stageA"] / 3600
    gate["base_acc_strict"], gate["A_acc"], gate["B_acc"] = base_g["acc_strict"], runs["A"]["acc_strict"], runs["B"]["acc_strict"]
    gate["A_minus_B_single_lr_points_info_only"] = 100 * (runs["A"]["acc_strict"] - runs["B"]["acc_strict"])
    gate["ok"] = all(v for k, v in gate.items() if k.startswith(("base_n", "runs_", "base_cs", "projection_within")))
    json.dump(gate, open(f"{R.out}/stageA_gate.json", "w"), indent=1)
    R.event("Stage-A ruler gate", ok=gate["ok"], gate=gate)
    if not gate["ok"]:
        raise Halt(6, "Stage-A ruler gate failed")


def sweep_and_seeds(R, arms):
    R.run_wave([train_job(R, arm, lr, 0, smoke=False) for arm in arms for lr in GRID[arm]])
    best = {arm: best_lr(R.out, arm)[0] for arm in arms}
    R.event("best lr (seed 0, GSM8K strict)", best=best)
    R.run_wave([train_job(R, arm, best[arm], s, smoke=False) for arm in arms for s in SEEDS if s != 0])


def phase1(R):
    R.begin("phase1", None)
    if not (os.path.exists(f"{R.out}/stageA_gate.json") and jsonf(f"{R.out}/stageA_gate.json")["ok"]):
        raise Halt(6, "the Stage-A gate has not passed; phase 1 not started")
    sweep_and_seeds(R, ["adamw", "muon"])
    rc = subprocess.run(PY + [f"{HERE}/readout.py", R.out, "--gate-only"]).returncode
    assert rc == 0, rc
    gate = jsonf(f"{R.out}/gap_gate.json")["gap_gate"]
    R.event("registered gap gate", **gate)
    if not gate["pass"]:
        raise Halt(7, "registered gap gate failed: the registration moves to Llama 2-7B (separate READY)")


def phase2(R):
    R.begin("phase2", None)
    assert jsonf(f"{R.out}/gap_gate.json")["gap_gate"]["pass"]
    sweep_and_seeds(R, ["graft_c", "graft_d"])
    jobs = []
    for arm in ["adamw", "muon", "graft_c", "graft_d"]:
        lr = best_lr(R.out, arm)[0]
        for s in SEEDS:
            d = run_dir(R.out, arm, lr, s)
            jobs.append(cs_job(f"{d}/model", f"{d}/cs", f"{os.path.basename(d)}_cs"))
    R.run_wave(jobs)


def readout(R):
    R.begin("readout", None)
    rc = subprocess.run(PY + [f"{HERE}/readout.py", R.out]).returncode
    R.event("readout", rc=rc)
    if rc != 0:
        raise Halt(rc, "readout.py failed")


def guardtest(R):
    """Sleeper jobs from guard_selftest.py through the same launch / tick / kill path (no model, no GPU)."""
    R.begin("guardtest", None)
    R.run_wave(jsonf(R.a.data))


STAGES = {"smoke": [stage_smoke], "stageA": [stage_a], "phase1": [phase1], "phase2": [phase2], "readout": [readout],
          "full": [stage_a, phase1, phase2, readout], "sweep": [], "guardtest": [guardtest]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--cap_card_h", required=True, type=float)
    a = ap.parse_args()
    for s in SIGS:
        signal.signal(s, on_signal)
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
