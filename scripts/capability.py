"""General-capability check: perplexity on held-out WikiText-2 test passages.

Lower is better; a small rise after unlearning means little damage to general
language ability. Cheap enough for CPU, unlike MMLU.

python scripts/capability.py --model Qwen/Qwen2.5-0.5B-Instruct [--adapter outputs/lora] --n 100
"""
import argparse
import json
import math

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--out")
ap.add_argument("--no-4bit", action="store_true", help="on a GPU, load in fp16/bf16 instead of 4-bit")
a = ap.parse_args()

path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
texts = [t.strip() for t in pq.read_table(path).column("text").to_pylist()
         if len(t.strip()) > 300 and not t.strip().startswith("=")][: a.n]

tok = AutoTokenizer.from_pretrained(a.model)
if torch.cuda.is_available():
    # 4-bit by default on a GPU, as in training and the audit (a 7B model in fp16 does not fit a T4)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kw = {"dtype": dtype, "device_map": "auto"}
    if not a.no_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
else:
    kw = {"dtype": torch.float32, "device_map": "auto"}
model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

nll, ntok = 0.0, 0
with torch.no_grad():
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids.to(model.device)
        loss = model(input_ids=ids, labels=ids).loss
        nll += loss.item() * (ids.shape[1] - 1)
        ntok += ids.shape[1] - 1
ppl = math.exp(nll / ntok)
print(f"perplexity on {len(texts)} WikiText-2 test passages: {ppl:.3f}")
if a.out:
    json.dump({"perplexity": ppl, "n_passages": len(texts), "tokens": ntok}, open(a.out, "w"))
