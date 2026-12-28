"""Multi-GPU stage runner with cumulative card-hour cap and whole-process-tree shutdown (muon-step-graft friend-8gpu).

Standalone portable runner for any multi-GPU Linux server (e.g. 8x A100/H100/H200/RTX Pro 6000):
  - No host-specific paths, no GPU-0 restriction, no maintenance blackout window.
  - Per-base provenance check against <work>/<base>/data/run_manifest.json.
  - Hardware-aware per-card VRAM guard (97% of each assigned GPU's memory.total via nvidia-smi).
  - Full Stage 1 (smoke, stageA, phase1 G2 dual gate, phase2 2x2 graft + readout) AND Stage 2
    (stage2_h1, stage2_h0, stage2_g, stage2_auto) wired end-to-end with automatic resume from done-markers.
  - Every trained model is deleted right after GSM8K+GSM-Plus and 5-task commonsense evaluation (kept_model_bytes = 0).

python -I queue_runner.py <stage> --base KEY --out OUT --data TRAIN_JSONL --gpus 0,1,2,3,4,5,6,7 --cap_card_h 120
Exit codes:
  0  done
  3  smoke failed or over smoke budget
  4  cumulative cap_card_h reached
  5  job failed or over per-job cap
  6  Stage-A ruler gate failed or projection over cap
  7  Stage 1 gate failed (gate_negative_report.json written) or C/D ended at grid edge before seeds
  8  assigned GPU memory.used reached card limit
  9  cleanly stopped by STOP file (re-run same command to resume)
 10  runner exception or signal
 12  leftover process survived SIGKILL or still holds a GPU after wave
"""
import argparse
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proctree import MARKER, SHIM_POLL_S, job_procs, kill_all, marked_procs, pid_is_marked, session_procs  # noqa: E402
from optim_graft import CALIB_STEPS, S2_CALIB_STEPS  # noqa: E402
from readout import (  # noqa: E402
    AUX_MAIN, FULL_ARMS, SCALE_ARM, auxgrid, best_aux, best_lr, best_tuned_lr,
    c_tuned_cell, gate_doomed, gate_seed_plan, grid, manifest_path_for_out, run_dir, tuned_grid,
)
from stage2_readout import (  # noqa: E402
    WD_ARMS, WD_VAL, best_g1_lr, best_stage2_lr, best_wd_lr, detect_path,
    g1_aux, g1_grid, stage2_grid, wd_grid,
)

PY = [sys.executable, "-I"]
TRAIN_CAP_H = {"olmo2-1b": 4.0, "qwen2.5-1.5b": 4.5, "smollm3-3b": 8.0}
EVAL_CAP_H = {"olmo2-1b": 1.5, "qwen2.5-1.5b": 1.5, "smollm3-3b": 2.5}
SMOKE_BUDGET_H = {"olmo2-1b": 2.0, "qwen2.5-1.5b": 2.5, "smollm3-3b": 4.0}
STAGE_A_MAX_H = {"olmo2-1b": 12.0, "qwen2.5-1.5b": 14.0, "smollm3-3b": 24.0}
STAGE_A_FRAC = 0.25
SMOKE_STEPS = {
    "adamw": 20, "muon": 20, "graft_c": 20, "graft_d": 20, "graft_e": 20,
    "graft_s": CALIB_STEPS + 10, "graft_s2": S2_CALIB_STEPS + 10,
    "muon_wnorm": 20, "graft_c_ema": 20, "graft_d_nest": 20,
}
SMOKE_ARMS = FULL_ARMS + ["graft_s2", "muon_wnorm", "graft_c_ema", "graft_d_nest"]
SMOKE_MID_LR = {
    "adamw": 2e-5, "muon": 5e-5, "graft_c": 2e-5, "graft_d": 5e-5, "graft_e": 2e-5,
    "graft_s2": 2e-5, "muon_wnorm": 1e-3, "graft_c_ema": 2e-5, "graft_d_nest": 5e-5,
}
GUARDTEST_MIB_LIMIT = 88000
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


def query_card_limits(gpus, is_guardtest):
    if is_guardtest:
        return {g: GUARDTEST_MIB_LIMIT for g in gpus}
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    totals = {l.split(",")[0].strip(): int(l.split(",")[1]) for l in q.stdout.strip().splitlines()}
    return {g: int(0.97 * totals[g]) for g in gpus}


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = os.path.abspath(a.out)
        self.logs = os.path.join(self.out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.lock = open(os.path.join(self.out, "runner.lock"), "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.path = os.path.join(self.out, "ledger.json")
        if os.path.exists(self.path):
            self.ledger = jsonf(self.path)
        else:
            assert not os.listdir(self.logs), f"ledger.json missing but {self.logs} has logs: refusing to reset the card-hour count"
            self.ledger = {"card_seconds": 0.0, "stage_seconds": {}, "events": [], "max_card_mib": {}, "running": {}, "last_tick": time.time()}
        self.gpus = a.gpus.split(",")
        self.card_limits = query_card_limits(self.gpus, a.stage == "guardtest" or a.stage == "sweep")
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

    def recover_orphans(self):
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
        over = {g: v for g, v in mib.items() if v >= self.card_limits[g]}
        if over:
            raise Halt(8, "card memory.used reached card limit; every job tree is killed", cards=over, limits=self.card_limits)
        if self.ledger["card_seconds"] >= self.cap_s:
            raise Halt(4, "CAP_STOP: cumulative card-hour cap reached; every job tree is killed",
                       card_h=self.ledger["card_seconds"] / 3600)
        if self.budget is not None and self.ledger["stage_seconds"][self.stage] >= self.budget[0]:
            raise Halt(self.budget[1], f"{self.stage} over its budget of {self.budget[0] / 3600:.2f} card-h",
                       stage_card_h=self.ledger["stage_seconds"][self.stage] / 3600)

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
        leftovers = lambda: session_procs(r["sid"], set())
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
            raise Halt(4, "CAP_STOP: cumulative card-hour cap already reached; nothing launched", card_h=self.ledger["card_seconds"] / 3600)
        if budget is not None and self.ledger["stage_seconds"][stage] >= budget[0]:
            raise Halt(budget[1], f"{stage} budget already used; nothing launched")

    def shutdown(self, halt):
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
        self.tick()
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
    assert not os.path.exists(f"{job['dir']}/model"), job["dir"]
    json.dump({"diverged": True, "bytes_freed": 0}, open(job["done"], "w"))


def train_job(R, arm, lr, aux, seed, smoke, matrix_wd=0.0):
    d = run_dir(R.out, arm, lr, aux, seed, matrix_wd=matrix_wd) + ("_smoke" if smoke else "")
    train = PY + [f"{HERE}/train.py", "--base", R.a.base, "--arm", arm, "--lr", f"{lr:g}", "--aux_lr", f"{aux:g}", "--seed", str(seed),
                  "--matrix_wd", f"{matrix_wd:g}", "--data", R.a.data, "--out", d]
    if smoke:
        segs = [[train + ["--max_steps", str(SMOKE_STEPS[arm]), "--smoke"], f"{d}/smoke_report.json"]]
    else:
        segs = [[train, f"{d}/train_summary.json"],
                [PY + [f"{HERE}/eval_gsm8k.py", f"{d}/model", f"{d}/gsm8k"], f"{d}/gsm8k/gsm8k_summary.json"],
                [PY + [f"{HERE}/eval_commonsense.py", f"{d}/model", f"{d}/cs"], f"{d}/cs/commonsense_summary.json"],
                [PY + [f"{HERE}/drop_model.py", d], f"{d}/model_dropped.json"]]
    return {"name": os.path.basename(d), "segments": segs, "done": segs[-1][1], "cap_h": TRAIN_CAP_H[R.a.base], "dir": d,
            "accept_rc": (0, 3) if smoke else (0,), "smoke": smoke}


def eval_job(R, script, model, out_dir, name, summary, extra):
    return {"name": name, "segments": [[PY + [f"{HERE}/{script}", model, out_dir, *extra], f"{out_dir}/{summary}"]],
            "done": f"{out_dir}/{summary}", "cap_h": EVAL_CAP_H[R.a.base], "accept_rc": (0,), "smoke": "smoke" in name}


def gsm_job(R, model, out_dir, name, extra=()):
    return eval_job(R, "eval_gsm8k.py", model, out_dir, name, "gsm8k_summary.json", extra)


def cs_job(R, model, out_dir, name, extra=()):
    return eval_job(R, "eval_commonsense.py", model, out_dir, name, "commonsense_summary.json", extra)


def settle(R, plan):
    while True:
        jobs = [train_job(R, arm, lr, aux, seed, smoke=False, matrix_wd=0.0) for arm, lr, aux, seed in plan()]
        if all(os.path.exists(j["done"]) for j in jobs):
            return
        R.run_wave(jobs)


def settle_wd(R, plan):
    """plan() returns [(arm, lr, aux, seed, matrix_wd), ...]."""
    while True:
        jobs = [train_job(R, arm, lr, aux, seed, smoke=False, matrix_wd=wd) for arm, lr, aux, seed, wd in plan()]
        if all(os.path.exists(j["done"]) for j in jobs):
            return
        R.run_wave(jobs)


def stage_smoke(R):
    R.begin("smoke", (SMOKE_BUDGET_H[R.a.base] * 3600, 3))
    for d in glob.glob(f"{R.out}/runs/*_smoke") + [f"{R.out}/smoke"]:
        shutil.rmtree(d, ignore_errors=True)
    base = os.environ["BASE_MODEL_DIR"]
    arm_jobs = [train_job(R, arm, SMOKE_MID_LR[arm], AUX_MAIN, 0, smoke=True, matrix_wd=0.0) for arm in SMOKE_ARMS]
    wd_smoke = train_job(R, "adamw", SMOKE_MID_LR["adamw"], AUX_MAIN, 0, smoke=True, matrix_wd=WD_VAL)
    hz = run_dir(R.out, "adamw", SMOKE_MID_LR["adamw"], AUX_MAIN, 0) + "_horizon_smoke"
    hz_train = PY + [f"{HERE}/train.py", "--base", R.a.base, "--arm", "adamw", "--lr", f"{SMOKE_MID_LR['adamw']:g}",
                     "--aux_lr", f"{AUX_MAIN:g}", "--seed", "0", "--matrix_wd", "0", "--data", R.a.data, "--out", hz, "--max_steps", "20"]
    hz_segs = [[hz_train, f"{hz}/train_summary.json"],
               [PY + [f"{HERE}/eval_gsm8k.py", f"{hz}/model", f"{hz}/gsm8k", "--limit", "2"], f"{hz}/gsm8k/gsm8k_summary.json"],
               [PY + [f"{HERE}/eval_commonsense.py", f"{hz}/model", f"{hz}/cs", "--limit", "5"], f"{hz}/cs/commonsense_summary.json"],
               [PY + [f"{HERE}/drop_model.py", hz], f"{hz}/model_dropped.json"]]
    horizon = {"name": os.path.basename(hz), "segments": hz_segs, "done": hz_segs[-1][1], "cap_h": TRAIN_CAP_H[R.a.base], "dir": hz,
               "accept_rc": (0,), "smoke": True}
    eval_jobs = [gsm_job(R, base, f"{R.out}/smoke/base_gsm8k", "base_gsm8k_smoke", ("--limit", "8")),
                 cs_job(R, base, f"{R.out}/smoke/base_cs", "base_cs_smoke", ("--limit", "20"))]
    R.run_wave(arm_jobs + [wd_smoke, horizon] + eval_jobs)
    keys = ("smoke_pass", "mechanism_ok", "min_frac_elements_changed", "params_not_moved", "max_mem_reserved_mib", "wall_s")
    reports = {j["name"]: {k: jsonf(j["done"])[k] for k in keys} for j in arm_jobs + [wd_smoke]}
    g = jsonf(f"{R.out}/smoke/base_gsm8k/gsm8k_summary.json")
    c = jsonf(f"{R.out}/smoke/base_cs/commonsense_summary.json")
    s2_dir = run_dir(R.out, "graft_s2", SMOKE_MID_LR["graft_s2"], AUX_MAIN, 0) + "_smoke"
    gate = {
        "base": R.a.base,
        "arms": reports,
        "arms_pass": all(r["smoke_pass"] for r in reports.values()),
        "graft_s2_froze_multipliers": os.path.exists(f"{s2_dir}/static_mult.json"),
        "horizon_ok": (jsonf(f"{hz}/gsm8k/gsm8k_summary.json")["n"] == 16 and
                       all(t["n"] == 5 for t in jsonf(f"{hz}/cs/commonsense_summary.json")["tasks"].values()) and
                       jsonf(f"{hz}/model_dropped.json")["bytes_freed"] > 0 and not os.path.exists(f"{hz}/model")),
        "horizon_train_max_mem_reserved_mib": jsonf(f"{hz}/train_summary.json")["max_mem_reserved_mib"],
        "base_gsm_items_64": g["n"] == 64,
        "base_cs_n_20_each": all(t["n"] == 20 for t in c["tasks"].values()),
        "base_cs_max_mem_reserved_mib": c["max_mem_reserved_mib"],
        "card_max_mib": {k: R.ledger["max_card_mib"][k] for k in R.gpus if k in R.ledger["max_card_mib"]},
        "card_limits": R.card_limits,
        "card_below_limit": all(R.ledger["max_card_mib"][k] < R.card_limits[k] for k in R.ledger["max_card_mib"]),
        "job_sweeps": R.sweeps,
        "no_survivors": all(not s["survivors"] for s in R.sweeps),
        "ledger_running_empty": R.ledger["running"] == {},
        "smoke_card_h": R.ledger["stage_seconds"]["smoke"] / 3600,
    }
    gate["ok"] = all(gate[k] for k in ("arms_pass", "graft_s2_froze_multipliers", "horizon_ok", "base_gsm_items_64",
                                       "base_cs_n_20_each", "card_below_limit", "no_survivors", "ledger_running_empty"))
    json.dump(gate, open(f"{R.out}/smoke_gate.json", "w"), indent=1)
    R.event("smoke gate", ok=gate["ok"])
    if not gate["ok"]:
        raise Halt(3, "smoke gate failed")


def stage_a(R):
    R.begin("stageA", (min(STAGE_A_MAX_H[R.a.base], STAGE_A_FRAC * R.a.cap_card_h) * 3600, 6))
    if not (os.path.exists(f"{R.out}/smoke_gate.json") and jsonf(f"{R.out}/smoke_gate.json")["ok"]):
        raise Halt(6, "the smoke gate has not passed; Stage A not started")
    base = os.environ["BASE_MODEL_DIR"]
    cells = [("adamw", 2e-5), ("muon", 5e-5)]
    jobs = [gsm_job(R, base, f"{R.out}/base/gsm8k", "base_gsm8k"), cs_job(R, base, f"{R.out}/base/cs", "base_cs")]
    jobs += [train_job(R, arm, lr, AUX_MAIN, 0, smoke=False) for arm, lr in cells]
    R.run_wave(jobs)
    dirs = [run_dir(R.out, arm, lr, AUX_MAIN, 0) for arm, lr in cells]
    runs = [jsonf(f"{d}/gsm8k/gsm8k_summary.json") for d in dirs]
    samples = {os.path.basename(d): [json.loads(l) for l in open(f"{d}/gsm8k/gsm8k_records.jsonl")][:8] for d in dirs}
    samples["base"] = [json.loads(l) for l in open(f"{R.out}/base/gsm8k/gsm8k_records.jsonl")][:8]
    json.dump(samples, open(f"{R.out}/stageA_samples.json", "w"), indent=1)
    seg_s = [jsonf(f"{d}/train_summary.json")["process_s"] + jsonf(f"{d}/gsm8k/gsm8k_summary.json")["wall_s"]
             + jsonf(f"{d}/cs/commonsense_summary.json")["wall_s"] for d in dirs]
    t_job = max(seg_s) / 3600 + 0.05
    phase1_jobs = 8 + 6 + 4 + 8
    gate = {
        "base_gsm_items": jsonf(f"{R.out}/base/gsm8k/gsm8k_summary.json")["n"] == 8 * 1319,
        "runs_parse_ge_0.95": all(r["parse_rate_strict"] >= 0.95 for r in runs),
        "runs_gsm8k_acc_ge_0.30": all(r["acc_strict_gsm8k"] >= 0.30 for r in runs),
        "runs_truncated_le_0.05": all(r["truncated_rate"] <= 0.05 for r in runs),
        "base_cs_counts": jsonf(f"{R.out}/base/cs/commonsense_summary.json")["tasks"] is not None,
        "t_job_card_h": t_job,
    }
    gate["projection_phase1_card_h"] = R.ledger["card_seconds"] / 3600 + phase1_jobs * t_job
    gate["projection_within_cap"] = gate["projection_phase1_card_h"] <= R.a.cap_card_h
    gate["stageA_card_h"] = R.ledger["stage_seconds"]["stageA"] / 3600
    gate["ok"] = all(v for k, v in gate.items() if k.startswith(("base_gsm", "runs_", "base_cs", "projection_within")))
    json.dump(gate, open(f"{R.out}/stageA_gate.json", "w"), indent=1)
    R.event("Stage-A ruler gate", ok=gate["ok"], t_job_card_h=t_job)
    if not gate["ok"]:
        raise Halt(6, "Stage-A ruler gate failed")


def phase1(R):
    R.begin("phase1", None)
    if not (os.path.exists(f"{R.out}/stageA_gate.json") and jsonf(f"{R.out}/stageA_gate.json")["ok"]):
        raise Halt(6, "the Stage-A gate has not passed; phase 1 not started")
    gate_arms = ("adamw", "muon")

    def doomed(after):
        if gate_doomed(R.out, after):
            R.event("SEARCH_INCOMPLETE: DEV-best at a grid edge after its extension", after=after)
            raise Halt(7, "SEARCH_INCOMPLETE: registered gate cannot pass on this base (grid edge)")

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
        if g["cause"] != "SEARCH_INCOMPLETE":
            seeds_str = ",".join(str(s) for s in g["seeds"])
            rc = subprocess.run(PY + [f"{HERE}/readout.py", R.out, "negative", "--seeds", seeds_str], stdout=subprocess.DEVNULL).returncode
            assert rc == 0, rc
        raise Halt(7, f"{g['cause']}: registered gate failed on this base (gate_negative_report.json written if applicable)")


def phase2(R):
    R.begin("phase2", None)
    g = jsonf(f"{R.out}/gate.json")
    assert g["pass"]
    plan = gate_seed_plan(g)
    n = plan["n_seeds"]
    settle(R, lambda: [(arm, lr, AUX_MAIN, 0) for arm in SCALE_ARM for lr in grid(R.out, arm)])
    complete = {arm: not best_lr(R.out, arm)[2] for arm in SCALE_ARM}
    cells = [tuple(g["cells"][k]) for k in ("A_eq", "B_eq", "A_tuned", "B_tuned")]
    tuned = [c for c in cells[2:] if c not in cells[:2]]
    c_tuned = ([c_tuned_cell(g, best_lr(R.out, "graft_c")[0])]
               if tuned and complete["graft_c"] and g["cells"]["B_tuned"][2] != AUX_MAIN else [])
    json.dump({**plan, "graft_search_complete": complete, "tuned_cells_trained": tuned, "c_at_b_tuned_aux": c_tuned},
              open(f"{R.out}/phase2_plan.json", "w"), indent=1)
    if not (complete["graft_c"] and complete["graft_d"]):
        R.event("SEARCH_INCOMPLETE_PHASE2: C or D DEV-best at a grid edge after its extension", complete=complete)
        raise Halt(7, "SEARCH_INCOMPLETE_PHASE2: C or D ended at grid edge before seeds")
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


def run_wd_round(R, n):
    settle_wd(R, lambda: [(arm, lr, AUX_MAIN, 0, WD_VAL) for arm in WD_ARMS for lr in wd_grid(R.out, arm)])
    picks = {arm: best_wd_lr(R.out, arm) for arm in WD_ARMS}
    usable = [arm for arm in WD_ARMS if picks[arm][0] is not None and not picks[arm][2]]
    if usable:
        settle_wd(R, lambda: [(arm, picks[arm][0], AUX_MAIN, s, WD_VAL) for arm in usable for s in range(1, n)])


def stage2_h1(R):
    """Path H1: Round H1-1 (S2, W2, optional S2_at_B_tuned_aux) + Round WD (wd=0.1 on A, B, C) + readout."""
    R.begin("stage2_h1", None)
    g = jsonf(f"{R.out}/gate.json")
    assert g["pass"]
    n = gate_seed_plan(g)["n_seeds"]
    s2_arms = ("graft_s2", "muon_wnorm")
    settle_wd(R, lambda: [(arm, lr, AUX_MAIN, 0, 0.0) for arm in s2_arms for lr in stage2_grid(R.out, arm)])
    picks = {arm: best_stage2_lr(R.out, arm) for arm in s2_arms}
    tuned_distinct = [tuple(g["cells"]["A_tuned"]), tuple(g["cells"]["B_tuned"])] != [tuple(g["cells"]["A_eq"]), tuple(g["cells"]["B_eq"])]
    s2_tuned = ([("graft_s2", picks["graft_s2"][0], g["cells"]["B_tuned"][2])]
                if tuned_distinct and g["cells"]["B_tuned"][2] != AUX_MAIN and picks["graft_s2"][0] is not None and not picks["graft_s2"][2]
                else [])
    usable = [arm for arm in s2_arms if picks[arm][0] is not None and not picks[arm][2]]
    settle_wd(R, lambda: list(dict.fromkeys(
        [(arm, picks[arm][0], AUX_MAIN, s, 0.0) for arm in usable for s in range(1, n)] +
        [(arm, lr, aux, s, 0.0) for arm, lr, aux in s2_tuned for s in range(n)]
    )))
    run_wd_round(R, n)
    rc = subprocess.run(PY + [f"{HERE}/stage2_readout.py", R.out, "h1"], stdout=subprocess.DEVNULL).returncode
    R.event("stage2_h1 readout written", rc=rc)
    if rc != 0:
        raise Halt(rc, "stage2_readout.py h1 failed")


def stage2_h0(R):
    """Path H0: Round H0-1 (C'=graft_c_ema, D'=graft_d_nest) + Round WD (wd=0.1 on A, B, C) + readout."""
    R.begin("stage2_h0", None)
    g = jsonf(f"{R.out}/gate.json")
    assert g["pass"]
    n = gate_seed_plan(g)["n_seeds"]
    h0_arms = ("graft_c_ema", "graft_d_nest")
    settle_wd(R, lambda: [(arm, lr, AUX_MAIN, 0, 0.0) for arm in h0_arms for lr in stage2_grid(R.out, arm)])
    picks = {arm: best_stage2_lr(R.out, arm) for arm in h0_arms}
    usable = [arm for arm in h0_arms if picks[arm][0] is not None and not picks[arm][2]]
    settle_wd(R, lambda: [(arm, picks[arm][0], AUX_MAIN, s, 0.0) for arm in usable for s in range(1, n)])
    run_wd_round(R, n)
    rc = subprocess.run(PY + [f"{HERE}/stage2_readout.py", R.out, "h0"], stdout=subprocess.DEVNULL).returncode
    R.event("stage2_h0 readout written", rc=rc)
    if rc != 0:
        raise Halt(rc, "stage2_readout.py h0 failed")


def stage2_g(R):
    """Path G: Round G-1 (forgetting-led graft C, D at B_tuned aux lr) + readout."""
    R.begin("stage2_g", None)
    g = jsonf(f"{R.out}/gate.json")
    assert not g["pass"]
    seeds = g["seeds"]
    aux = g1_aux(R.out)
    g_arms = ("graft_c", "graft_d")
    settle_wd(R, lambda: [(arm, lr, aux, 0, 0.0) for arm in g_arms for lr in g1_grid(R.out, arm)])
    picks = {arm: best_g1_lr(R.out, arm) for arm in g_arms}
    usable = [arm for arm in g_arms if picks[arm][0] is not None and not picks[arm][2]]
    settle_wd(R, lambda: [(arm, picks[arm][0], aux, s, 0.0) for arm in usable for s in seeds if s != 0])
    rc = subprocess.run(PY + [f"{HERE}/stage2_readout.py", R.out, "g"], stdout=subprocess.DEVNULL).returncode
    R.event("stage2_g readout written", rc=rc)
    if rc != 0:
        raise Halt(rc, "stage2_readout.py g failed")


def stage2_auto(R):
    """Dispatch Stage 2 path automatically from Stage 1 outputs (prereg/stage2_prereg.md section 0)."""
    route = detect_path(R.out)
    R.event("stage2_auto route", **route)
    p = route["path"]
    if p == "h1":
        stage2_h1(R)
    elif p == "h0":
        stage2_h0(R)
    elif p == "g":
        stage2_g(R)
    else:
        json.dump(route, open(f"{R.out}/stage2_skipped.json", "w"), indent=1)


def guardtest(R):
    R.begin("guardtest", None)
    R.run_wave(jsonf(R.a.data))


STAGES = {
    "smoke": [stage_smoke],
    "stageA": [stage_a],
    "phase1": [phase1],
    "phase2": [phase2],
    "readout": [readout],
    "full": [stage_a, phase1, phase2, readout],
    "stage2_h1": [stage2_h1],
    "stage2_h0": [stage2_h0],
    "stage2_g": [stage2_g],
    "stage2_auto": [stage2_auto],
    "sweep": [],
    "guardtest": [guardtest],
}


def release_query(gpus, out):
    q = subprocess.run(["nvidia-smi", "-i", ",".join(gpus), "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True)
    pids = [int(x) for x in q.stdout.split()] if q.returncode == 0 else []
    return [p for p in pids if pid_is_marked(p, out)], q.returncode


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def scripts_sha():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        h.update(os.path.basename(f).encode() + b"\0" + open(f, "rb").read())
    return h.hexdigest()


def check_frozen(a):
    """Verify scripts/*.py, uv.lock, training data, and any existing runs match <work>/<base>/data/run_manifest.json."""
    root = os.path.dirname(HERE)
    man = jsonf(manifest_path_for_out(a.out))
    assert scripts_sha() == man["scripts_sha"], ("scripts differ from run_manifest.json; re-run --precheck if you edited scripts", scripts_sha(), man["scripts_sha"])
    assert {os.path.basename(f): file_sha(f) for f in glob.glob(os.path.join(HERE, "*.py"))} == man["file_sha"]
    assert file_sha(os.path.join(root, "uv.lock")) == man["uv_lock_sha"], "uv.lock differs from run_manifest.json"
    assert file_sha(a.data) == man["data_sha"], "training data differs from run_manifest.json"
    assert a.base == man["base"], (a.base, man["base"])
    for f in glob.glob(os.path.join(a.out, "runs", "*", "train_summary.json")) + glob.glob(os.path.join(a.out, "runs", "*", "diverged.json")):
        assert jsonf(f)["code_sha"] == man["code_sha"], ("existing run was made by other code; refusing to mix runs", f)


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
