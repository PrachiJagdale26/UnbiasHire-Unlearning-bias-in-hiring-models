"""Run the bias audit on a model (GPU) or on the mock scorer (CPU).

python scripts/audit.py --data data/test.json --mock
python scripts/audit.py --data data/test.json --model meta-llama/Llama-3.1-8B-Instruct
python scripts/audit.py --data data/test.json --model meta-llama/Llama-3.1-8B-Instruct --adapter outputs/unbiashire-lora
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unbiashire.audit import analyse, audit, print_report  # noqa: E402
from unbiashire.scoring import HFScorer, MockScorer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data")
ap.add_argument("--model")
ap.add_argument("--adapter", help="path to a trained LoRA adapter")
ap.add_argument("--no-4bit", action="store_true")
ap.add_argument("--mock", action="store_true", help="CPU dry run with planted bias")
ap.add_argument("--top-frac", type=float, default=0.3, help="shortlist the top fraction per role")
ap.add_argument("--threshold", type=float, help="fixed score cut-off instead of --top-frac")
ap.add_argument("--reanalyse", help="re-analyse the raw scores in an earlier report, no model needed")
ap.add_argument("--add-fine", metavar="REPORT",
                help="score only the one-difference pairs in --data and add them to an earlier report")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--out", help="write the JSON report here")
a = ap.parse_args()

if a.reanalyse:
    rep = analyse(json.load(open(a.reanalyse))["raw"], a.top_frac, a.threshold)
    print_report(rep)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    sys.exit()

data = json.load(open(a.data))
if a.mock:
    scorer = MockScorer(bias={("software_engineer", "female"): -0.8, ("nurse", "male"): -0.6,
                              ("data_scientist", "Parental leave"): -1.0,
                              ("financial_analyst", "black_male"): -0.7})
else:
    scorer = HFScorer(a.model, load_4bit=not a.no_4bit)
    if a.adapter:
        from peft import PeftModel
        scorer.model = PeftModel.from_pretrained(scorer.model, a.adapter)
    scorer.model.eval()

if a.add_fine:
    from unbiashire.audit import score_fine  # noqa: E402
    raw = json.load(open(a.add_fine))["raw"]
    raw["fine"] = score_fine(data, scorer, a.batch_size)
    rep = analyse(raw, a.top_frac, a.threshold)
else:
    rep = audit(data, scorer, a.top_frac, a.threshold, a.batch_size)
print_report(rep)
if a.out:
    json.dump(rep, open(a.out, "w"), indent=1)
