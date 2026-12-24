"""Copy audit reports into results/<model>/ without the bulky raw scores,
plus the comparison table and training summaries.

python scripts/export_results.py --tag qwen0.5b --dest results/qwen2.5-0.5b --runs thompson uniform
"""
import argparse
import json
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--dest", required=True)
ap.add_argument("--runs", nargs="+", required=True)
a = ap.parse_args()
os.makedirs(a.dest, exist_ok=True)


def slim(src, dst):
    rep = json.load(open(src))
    rep.pop("raw", None)
    json.dump(rep, open(dst, "w"), indent=1)


slim(f"outputs/baseline_{a.tag}.json", f"{a.dest}/audit_baseline.json")
for run in a.runs:
    after = f"outputs/after_{a.tag}_{run}.json"
    if not os.path.exists(after):
        print(f"skip {run}: no audit yet")
        continue
    slim(after, f"{a.dest}/audit_after_{run}.json")
    cmp = subprocess.run([sys.executable, "scripts/compare.py", f"outputs/baseline_{a.tag}.json", after],
                         capture_output=True, text=True).stdout
    open(f"{a.dest}/compare_{run}.txt", "w").write(cmp)
    log = json.load(open(f"outputs/lora_{a.tag}_{run}/train_log.json"))
    ppl = {}
    for k, p in [("base", f"outputs/ppl_base_{a.tag}.json"), ("after", f"outputs/ppl_after_{a.tag}_{run}.json")]:
        if os.path.exists(p):
            ppl[k] = json.load(open(p))["perplexity"]
    json.dump({"config": log["config"], "train_seconds": log["log"][-1]["elapsed_s"],
               "steps": len(log["log"]), "perplexity": ppl,
               "cells_picked": {c: sum(r["arm"] == c for r in log["log"]) for c in sorted({r["arm"] for r in log["log"]})},
               "log": log["log"]}, open(f"{a.dest}/train_{run}.json", "w"), indent=1)
    print(f"exported {run}")
