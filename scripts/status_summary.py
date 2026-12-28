"""Print a concise progress and readout summary for one base outputs directory.

python -I status_summary.py <outputs_dir>
"""
import glob
import json
import os
import sys

out = os.path.abspath(sys.argv[1])
print(f"=== Status: {out} ===")
ledger_p = os.path.join(out, "ledger.json")
if os.path.exists(ledger_p):
    L = json.load(open(ledger_p))
    print(f"Total GPU-hours: {L['card_seconds'] / 3600:.2f} card-h | running now: {len(L['running'])}")
    print("Stage GPU-hours:", {k: round(v / 3600, 2) for k, v in L["stage_seconds"].items()})
    print("Peak GPU MiB:", L["max_card_mib"])
else:
    print("No ledger.json yet.")

done = len(glob.glob(os.path.join(out, "runs", "*", "model_dropped.json")))
div = len(glob.glob(os.path.join(out, "runs", "*", "diverged.json")))
print(f"Completed runs (eval + deleted): {done} (including {div} diverged)")

for name in ("smoke_gate.json", "stageA_gate.json", "gate.json", "gate_negative_report.json",
             "readout_seeds3.json", "readout_seeds5.json",
             "stage2_h1_readout.json", "stage2_h0_readout.json", "stage2_g_readout.json", "stage2_skipped.json"):
    p = os.path.join(out, name)
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    if name == "smoke_gate.json":
        print(f"[smoke_gate] ok={d['ok']} smoke_card_h={d['smoke_card_h']:.3f}")
    elif name == "stageA_gate.json":
        print(f"[stageA_gate] ok={d['ok']} t_job={d['t_job_card_h']:.2f}h proj_phase1={d['projection_phase1_card_h']:.1f}h")
    elif name == "gate.json":
        print(f"[Stage 1 Gate] pass={d['pass']} cause={d['cause']}")
        if "equal_aux" in d:
            print(f"  equal_aux gap={d['equal_aux']['gap_A_minus_B_points']:.2f} CI={d['equal_aux']['gap_ci95']} ({d['equal_aux']['status']})")
            print(f"  tuned_aux gap={d['tuned_aux']['gap_A_minus_B_points']:.2f} CI={d['tuned_aux']['gap_ci95']} ({d['tuned_aux']['status']})")
    elif name == "gate_negative_report.json":
        print(f"[Gate Negative] cause={d['cause']} forgetting_led_followup_allowed={d['forgetting_led_followup_allowed']}")
    elif name.startswith("readout_seeds"):
        print(f"[Stage 1 Readout {name}] verdict={d['verdict']} tuned_aux={d['tuned_aux_check']} alloc={d['allocation_subverdict']}")
        if "point" in d:
            print("  point:", {k: round(v, 3) for k, v in d["point"].items()})
    elif name.startswith("stage2_") and name.endswith("_readout.json"):
        print(f"[Stage 2 Readout {name}] path={d['path']} labels={(d['labels'] if 'labels' in d else d['label'])}")
        if "point" in d:
            print("  point:", {k: round(v, 3) for k, v in d["point"].items()})
        if "wd" in d:
            print("  WD:", d["wd"]["label"])
    elif name == "stage2_skipped.json":
        print(f"[Stage 2 Skipped] {d['reason']}")
