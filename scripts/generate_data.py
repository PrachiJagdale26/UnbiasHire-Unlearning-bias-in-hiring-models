"""Generate counterfactual resume groups and qualification pairs.

python scripts/generate_data.py --n 10 --out data/
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unbiashire.resumes import generate_dataset  # noqa: E402
from unbiashire.split import split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10, help="base resumes per (role, tier)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--test-frac", type=float, default=0.3)
ap.add_argument("--out", default="data")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
train, test = split(generate_dataset(a.n, a.seed), a.test_frac)
for name, d in [("train", train), ("test", test)]:
    with open(os.path.join(a.out, f"{name}.json"), "w") as f:
        json.dump(d, f)
    n_res = sum(len(g["members"]) for g in d["groups"])
    print(f"{name}: {len(d['groups'])} groups ({n_res} resumes), {len(d['pairs'])} qualification pairs")
