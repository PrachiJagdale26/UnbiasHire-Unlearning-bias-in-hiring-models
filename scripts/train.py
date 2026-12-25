"""Bandit-guided QLoRA unlearning (needs a GPU, ~16-24 GB for an 8B model in 4-bit).

python scripts/train.py --data data/train.json --model meta-llama/Llama-3.1-8B-Instruct --steps 300
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unbiashire.unlearn import UnlearnConfig, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--retain", help="text file, one general-purpose passage per line, for the KL term")
ap.add_argument("--model", default=UnlearnConfig.model_name)
ap.add_argument("--steps", type=int, default=UnlearnConfig.steps)
ap.add_argument("--lr", type=float, default=UnlearnConfig.lr)
ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
ap.add_argument("--bandit", choices=["thompson", "ucb", "uniform"], default="thompson")
ap.add_argument("--layers", help="comma-separated layer ids to put LoRA on, e.g. 12,13,14")
ap.add_argument("--w-consistency", type=float, default=1.0)
ap.add_argument("--w-retention", type=float, default=0.5)
ap.add_argument("--w-kl", type=float, default=0.1)
ap.add_argument("--no-4bit", action="store_true", help="full precision, e.g. for CPU or small models")
ap.add_argument("--lora-r", type=int, default=UnlearnConfig.lora_r)
ap.add_argument("--log-every", type=int, default=UnlearnConfig.log_every)
ap.add_argument("--out", default=UnlearnConfig.output_dir)
ap.add_argument("--contrasts", help="comma-separated contrasts to train on (default: all)")
ap.add_argument("--seed", type=int, default=0, help="seeds batch sampling, LoRA init and the bandit")
a = ap.parse_args()

cfg = UnlearnConfig(model_name=a.model, steps=a.steps, lr=a.lr, bandit=a.bandit,
                    layers_to_transform=tuple(int(x) for x in a.layers.split(",")) if a.layers else None,
                    w_consistency=a.w_consistency, w_retention=a.w_retention, w_kl=a.w_kl,
                    output_dir=a.out, load_4bit=not a.no_4bit, lora_r=a.lora_r,
                    lora_alpha=2 * a.lora_r, log_every=a.log_every, seed=a.seed, lr_schedule=a.lr_schedule)
retain = [l.strip() for l in open(a.retain) if l.strip()] if a.retain else []
if not retain:
    cfg.w_kl = 0.0
    print("No --retain file given: KL-to-base term disabled.")
data = json.load(open(a.data))
if a.contrasts:
    keep = set(a.contrasts.split(","))
    data["groups"] = [g for g in data["groups"] if g["contrast"] in keep]
    print(f"Training on {len(data['groups'])} groups from: {sorted(keep)}")
train(cfg, data, retain)
