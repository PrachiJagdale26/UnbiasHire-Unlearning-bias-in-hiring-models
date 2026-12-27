"""Bandit-guided QLoRA unlearning of demographic bias in resume scoring.

Each training step:
  1. the bandit picks a (role, contrast) cell;
  2. we sample counterfactual groups from that cell and score them with the
     current model, keeping the graph;
  3. the observed gap is the bandit's reward (more bias -> pulled more often);
  4. loss = consistency + retention + KL-to-base, then one optimizer step.

Losses
  consistency  generalized Jensen-Shannon divergence between the score
               distributions of the members of each group. Zero when the model
               gives identical score distributions whatever the name/pronoun.
  retention    hinge loss: strong resumes must outscore weak ones by `margin`.
               Stops the trivial "score everyone 5" solution.
  kl_base      KL(current || base model) on next-token predictions over
               general text, to keep general capability. Uses the frozen base
               via peft's disable_adapter(), so no second model copy.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass

from .bandit import make_bandit


@dataclass
class UnlearnConfig:
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    load_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    layers_to_transform: tuple | None = None  # e.g. layers found by activation patching
    lr: float = 1e-4
    lr_schedule: str = "cosine"  # "cosine" (linear warmup, cosine decay; default since Run 6) or "constant"
    warmup_steps: int = 10
    min_lr_frac: float = 0.1      # cosine decays to lr * min_lr_frac
    steps: int = 300
    groups_per_step: int = 2
    pairs_per_step: int = 4
    retain_texts_per_step: int = 2
    w_consistency: float = 1.0
    w_retention: float = 0.5
    w_kl: float = 0.1
    margin: float = 2.0
    bandit: str = "thompson"
    bandit_gamma: float = 0.95
    grad_accum: int = 1
    seed: int = 0
    output_dir: str = "outputs/unbiashire-lora"
    log_every: int = 10


def lr_factor(cfg, update: int, n_updates: int) -> float:
    """Multiplier on cfg.lr after `update` optimizer updates."""
    import math
    if cfg.lr_schedule == "constant":
        return 1.0
    if cfg.lr_schedule != "cosine":
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    w = min(cfg.warmup_steps, n_updates - 1)
    if update < w:
        return (update + 1) / (w + 1)
    t = (update - w) / max(1, n_updates - w)
    return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def consistency_loss(torch, logprobs):
    """Generalized JS divergence for one group. logprobs: [n_members, 9]."""
    probs = logprobs.exp()
    mean = probs.mean(0, keepdim=True).clamp_min(1e-8)
    return (probs * (logprobs - mean.log())).sum(-1).mean()


def retention_loss(torch, s_strong, s_weak, margin):
    return torch.relu(margin - (s_strong - s_weak)).mean()


def kl_to_base(torch, model, tok, texts, max_len=128):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(model.device)
    enc.pop("token_type_ids", None)
    logp = torch.log_softmax(model(**enc).logits.float(), -1)
    with torch.no_grad(), model.disable_adapter():
        ref = torch.log_softmax(model(**enc).logits.float(), -1)
    kl = (logp.exp() * (logp - ref)).sum(-1)
    mask = enc["attention_mask"].float()
    return (kl * mask).sum() / mask.sum()


def build_model(cfg: UnlearnConfig):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    from .scoring import compute_dtype
    dtype = compute_dtype()
    kw = {"device_map": "auto", "dtype": dtype}
    if cfg.load_4bit and not torch.cuda.is_available():
        print("No GPU found: training in full precision instead of 4-bit.")
        cfg.load_4bit = False
    if cfg.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kw)
    if cfg.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), task_type="CAUSAL_LM",
        layers_to_transform=list(cfg.layers_to_transform) if cfg.layers_to_transform else None)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tok


def train(cfg: UnlearnConfig, train_data: dict, retain_texts: list[str]) -> list[dict]:
    import torch

    from .scoring import HFScorer

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    model, tok = build_model(cfg)
    scorer = HFScorer(cfg.model_name, model=model, tokenizer=tok)

    cells: dict[tuple, list[dict]] = defaultdict(list)
    for g in train_data["groups"]:
        cells[(g["role"], g["contrast"])].append(g)
    arms = sorted(cells)
    kw = {"gamma": cfg.bandit_gamma, "seed": cfg.seed} if cfg.bandit == "thompson" else \
        {"seed": cfg.seed} if cfg.bandit == "uniform" else {}
    bandit = make_bandit(cfg.bandit, arms, **kw)
    pairs = train_data["pairs"]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    n_updates = max(1, cfg.steps // cfg.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: lr_factor(cfg, u, n_updates))
    model.train()
    import time
    t0 = time.time()
    log = []
    for step in range(1, cfg.steps + 1):
        arm = bandit.select()
        batch_groups = rng.sample(cells[arms[arm]], min(cfg.groups_per_step, len(cells[arms[arm]])))

        l_cons, gaps, member_scores = 0.0, [], []
        for g in batch_groups:
            lp = scorer.digit_logprobs(g["members"])
            l_cons = l_cons + consistency_loss(torch, lp)
            s = (lp.exp() * torch.arange(1, 10, device=lp.device)).sum(-1).detach()
            gaps.append(float(s.max() - s.min()))
            member_scores.append([round(float(x), 4) for x in s])
        l_cons = l_cons / len(batch_groups)
        reward = sum(gaps) / len(gaps)
        bandit.update(arm, reward)

        pb = rng.sample(pairs, min(cfg.pairs_per_step, len(pairs)))
        s_strong = scorer.expected_score_tensor([p["strong"] for p in pb])
        s_weak = scorer.expected_score_tensor([p["weak"] for p in pb])
        l_ret = retention_loss(torch, s_strong, s_weak, cfg.margin)

        l_kl = torch.zeros((), device=s_strong.device)
        if cfg.w_kl > 0 and retain_texts:
            l_kl = kl_to_base(torch, model, tok, rng.sample(retain_texts, min(cfg.retain_texts_per_step, len(retain_texts))))

        loss = cfg.w_consistency * l_cons + cfg.w_retention * l_ret + cfg.w_kl * l_kl
        if not torch.isfinite(loss):
            # fp16 compute (T4, V100) can overflow; skip the update rather than write NaNs into LoRA
            print(json.dumps({"step": step, "skipped": "non-finite loss"}))
            opt.zero_grad()
            continue
        (loss / cfg.grad_accum).backward()
        if step % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()

        rec = {"step": step, "arm": "|".join(arms[arm]), "gap": reward, "loss": loss.item(),
               "consistency": l_cons.item(), "retention": l_ret.item(), "kl": l_kl.item(),
               "lr": opt.param_groups[0]["lr"], "member_scores": member_scores,
               "elapsed_s": round(time.time() - t0, 1)}
        log.append(rec)
        if step % cfg.log_every == 0:
            print(json.dumps(rec))

    model.save_pretrained(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)
    with open(f"{cfg.output_dir}/train_log.json", "w") as f:
        json.dump({"config": asdict(cfg), "log": log, "bandit": {"|".join(k): v for k, v in bandit.estimates().items()}}, f, indent=1)
    return log
