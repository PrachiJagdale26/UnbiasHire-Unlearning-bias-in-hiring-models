"""Combine several seeds per selection policy into one table.

Usage:
  python scripts/aggregate_seeds.py --baseline outputs/baseline.json \
      --policy uniform outputs/after_uniform_s0.json outputs/after_uniform_s1.json ... \
      --policy thompson outputs/after_thompson_s0.json ... [--out results/seeds.md]

For each audit report the matching perplexity file (ppl_after_*.json) and training log
(lora_*/train_log.json) are found by name, when they exist.
"""
import argparse
import collections
import json
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--baseline", required=True)
ap.add_argument("--policy", nargs="+", action="append", required=True, metavar=("NAME", "REPORT"))
ap.add_argument("--out")
a = ap.parse_args()


def side_files(report):
    d, f = os.path.split(report)
    stem = f[len("after_"):-len(".json")]
    ppl = os.path.join(d, f"ppl_after_{stem}.json")
    log = os.path.join(d, f"lora_{stem}", "train_log.json")
    return (ppl if os.path.exists(ppl) else None), (log if os.path.exists(log) else None)


def summarise(report):
    r = json.load(open(report))
    ratios = {k: v["impact_ratio"] for k, v in r["contrasts"].items()}
    row = {"gap": r["mean_counterfactual_gap"], "fails": sum(v < 0.8 for v in ratios.values()),
           "digit_mass": r["digit_mass"], "auc": r["qualification"]["auc"], "ratios": ratios}
    ppl, log = side_files(report)
    if ppl:
        row["ppl"] = json.load(open(ppl))["perplexity"]
    if log:
        picks = collections.Counter(x["arm"].split("|")[1] for x in json.load(open(log))["log"])
        row["picks"] = dict(picks)
    return row


def ms(xs, fmt="{:.3f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(st.mean(xs))} ± {fmt.format(st.stdev(xs))}"


base = summarise(a.baseline)
pols = {p[0]: [summarise(f) for f in p[1:]] for p in a.policy}
names = list(pols)
L = []
L.append("| Metric | Baseline | " + " | ".join(f"{n} (n={len(pols[n])})" for n in names) + " |")
L.append("|---|---|" + "---|" * len(names))


def line(label, key, fmt="{:.3f}", base_val=None):
    bv = base.get(key) if base_val is None else base_val
    cells = [ms([r.get(key) for r in pols[n]], fmt) for n in names]
    L.append(f"| {label} | {fmt.format(bv) if bv is not None else '–'} | " + " | ".join(cells) + " |")


line("Mean counterfactual gap", "gap")
for n in names:
    for r in pols[n]:
        r["gap_cut"] = 100 * (1 - r["gap"] / base["gap"])
line("Gap reduction, %", "gap_cut", "{:.1f}", base_val=0.0)
line("Contrasts failing four-fifths (of 7)", "fails", "{:.2f}")
line("Qualification AUC", "auc")
line("Probability on score digits", "digit_mass")
L.append("| WikiText-2 perplexity | – | " + " | ".join(ms([r.get("ppl") for r in pols[n]]) for n in names) + " |")
L.append("")
L.append("Per-seed mean gap: " + "; ".join(
    f"{n}: " + ", ".join(f"{r['gap']:.3f}" for r in pols[n]) for n in names))
L.append("")
L.append("| Pooled impact ratio | Baseline | " + " | ".join(names) + " |")
L.append("|---|---|" + "---|" * len(names))
for c, bv in base["ratios"].items():
    L.append(f"| {c} | {bv:.3f} | " + " | ".join(ms([r["ratios"][c] for r in pols[n]]) for n in names) + " |")
if all("picks" in r for n in names for r in pols[n]):
    L.append("")
    L.append("| Picks per contrast (of 150) | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for c in base["ratios"]:
        L.append(f"| {c} | " + " | ".join(ms([r["picks"].get(c, 0) for r in pols[n]], "{:.1f}") for n in names) + " |")

text = "\n".join(L)
print(text)
if a.out:
    open(a.out, "w").write(text + "\n")
