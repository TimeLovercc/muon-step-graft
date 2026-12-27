"""Delete a finished run's model after its evaluations (kept_model_bytes = 0) and record the bytes freed. Resumable: the size is
written to model_dropping.json before the delete, and the final marker model_dropped.json is a rename of it.

python -I drop_model.py <run_dir>     (requires <run_dir>/gsm8k/gsm8k_summary.json and <run_dir>/cs/commonsense_summary.json)
"""
import json
import os
import shutil
import sys

d = sys.argv[1]
assert os.path.exists(os.path.join(d, "gsm8k", "gsm8k_summary.json")) and os.path.exists(os.path.join(d, "cs", "commonsense_summary.json")), d
m = os.path.join(d, "model")
pending = os.path.join(d, "model_dropping.json")
if os.path.exists(m):
    freed = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(m) for f in fs)
    json.dump({"bytes_freed": freed}, open(pending, "w"))
    shutil.rmtree(m)
os.replace(pending, os.path.join(d, "model_dropped.json"))
print(open(os.path.join(d, "model_dropped.json")).read())
