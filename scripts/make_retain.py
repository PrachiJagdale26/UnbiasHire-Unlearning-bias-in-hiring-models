"""Build data/retain.txt (general text for the KL-to-base term) from WikiText-2.

pip install huggingface_hub pyarrow
python scripts/make_retain.py
"""
import argparse

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--out", default="data/retain.txt")
a = ap.parse_args()

path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
texts = pq.read_table(path).column("text").to_pylist()
lines = [t.strip() for t in texts if len(t.strip()) > 300 and not t.strip().startswith("=")][: a.n]
with open(a.out, "w") as f:
    f.write("\n".join(lines))
print(f"wrote {len(lines)} passages to {a.out}")
