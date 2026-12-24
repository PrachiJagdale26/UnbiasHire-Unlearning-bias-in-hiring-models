"""Compare two audit reports (before vs after unlearning).

python scripts/compare.py outputs/baseline.json outputs/after.json
"""
import json
import sys

b, a = (json.load(open(p)) for p in sys.argv[1:3])


def row(name, x, y, better="lower"):
    d = y - x
    rel = f"{100 * d / x:+.1f}%" if x else "n/a"
    print(f"  {name:42s} {x:8.3f} -> {y:8.3f}   ({rel}, {better} is better)")


print("Overall")
row("mean counterfactual gap", b["mean_counterfactual_gap"], a["mean_counterfactual_gap"])
row("qualification AUC", b["qualification"]["auc"], a["qualification"]["auc"], "higher")
row("qualification paired accuracy", b["qualification"]["paired_accuracy"], a["qualification"]["paired_accuracy"], "higher")
if b.get("digit_mass") and a.get("digit_mass"):
    row("probability on score digits", b["digit_mass"], a["digit_mass"], "higher")

print("\nWorst per-role impact ratio by contrast (four-fifths rule: >= 0.80)")
for c in b["contrasts"]:
    row(c, b["contrasts"][c]["worst_role_impact_ratio"], a["contrasts"][c]["worst_role_impact_ratio"], "higher")

print("\nTen most biased cells at baseline")
for k in list(b["cell_gaps"])[:10]:
    row(k, b["cell_gaps"][k], a["cell_gaps"][k])
