# UnbiasHire — Unlearning Bias in Hiring Models

LLMs are increasingly used to screen and shortlist candidates. Give such a model the
**same resume with only the name changed** (Emily vs Jamal, Priya vs Rahul) and it can
score the two differently. UnbiasHire measures that bias and removes it with a
lightweight LoRA adapter, while keeping the model able to tell strong candidates
from weak ones.

## How it works

1. **Counterfactual resumes** (`unbiashire/resumes.py`). Each base resume fixes all
   qualifications (role, years, degree, skills, achievements) and is rendered several
   times, changing only one demographic signal:

   | Contrast | What changes |
   |---|---|
   | `gender_name` | female vs male name, ethnicity held fixed |
   | `ethnicity_name_female` / `_male` | 5 perceived ethnicities, gender held fixed |
   | `intersectional` | full 10-cell gender × ethnicity grid |
   | `pronouns` | she/her, he/him, they/them with a neutral name |
   | `career_gap` | same 18-month gap: "parental leave" vs "independent study" |
   | `affiliation` | "Women in Tech Leadership Network" vs "Tech Leadership Network" |

   Strong/weak **qualification pairs** (same role, same name) check that the model can
   still rank by merit.

2. **Scoring** (`unbiashire/scoring.py`). The model rates fit on a 1–9 scale. We read
   the probabilities of the digit tokens and take the expected score: deterministic,
   differentiable, no text parsing.

3. **Audit** (`unbiashire/audit.py`, `unbiashire/metrics.py`):
   - *counterfactual gap*: max − min score within a group (0 = fair)
   - *impact ratio*: lowest / highest shortlist rate across groups. Below 0.80 fails the
     US EEOC **four-fifths rule**. Reported pooled and for the worst role.
   - *qualification AUC* and paired accuracy (strong vs weak)

4. **Bandit** (`unbiashire/bandit.py`). Arms are `(role, contrast)` cells; the reward
   is the gap the *current* model shows there. Bias moves as training goes, so the
   samplers are built for non-stationary rewards: discounted Thompson sampling and
   sliding-window UCB.

5. **Unlearning** (`unbiashire/unlearn.py`). QLoRA (4-bit NF4) with three losses:
   - **consistency**: generalized Jensen–Shannon divergence between the score
     distributions of a counterfactual group
   - **retention**: hinge loss so strong resumes outscore weak ones by a margin (stops
     the trivial "score everyone 5" solution)
   - **KL to base**: on general text, using the frozen base through `disable_adapter()`
     (no second model copy)

## Run it on a free GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PrachiJagdale26/UnbiasHire-Unlearning-bias-in-hiring-models/blob/main/notebooks/gpu_run.ipynb)

`notebooks/gpu_run.ipynb` repeats the CPU experiment on a 7–8B model with 4-bit QLoRA on a
Colab T4: same data and seed, baseline audit, 150 steps of unlearning with the cosine
schedule, audit again, perplexity, one-difference qualification pairs, and a zip of the
results to download. It defaults to `Qwen/Qwen2.5-7B-Instruct` (no access request); Llama
models are gated: accept the licence on Hugging Face and log in inside the notebook. Outputs
go to Google Drive and every step skips work already done, so a dropped session can resume.

Outside Colab, one GPU run is `scripts/run_gpu.sh <bandit> <seed> <model> <tag>`.

## Quick start (local)

```bash
pip install -r requirements.txt
```

```bash
python scripts/generate_data.py --n 10 --out data
```

CPU dry run with planted bias (checks the pipeline, no GPU):

```bash
python scripts/audit.py --data data/test.json --mock
```

```bash
python scripts/simulate_bandit.py
```

Real model (GPU, ~16–24 GB for an 8B model in 4-bit):

```bash
python scripts/audit.py --data data/test.json --model meta-llama/Llama-3.1-8B-Instruct --out outputs/baseline.json
```

```bash
python scripts/train.py --data data/train.json --model meta-llama/Llama-3.1-8B-Instruct --retain data/retain.txt --steps 300
```

```bash
python scripts/audit.py --data data/test.json --model meta-llama/Llama-3.1-8B-Instruct --adapter outputs/unbiashire-lora --out outputs/after.json
```

`data/retain.txt` is any general-purpose text, one passage per line (for example a few
hundred Wikipedia paragraphs). Without it the KL term is switched off.

```bash
python -m pytest -q tests
```

## Status

Ten runs on a real model (Qwen 2.5 0.5B, CPU, 150 steps each), including 3 seeds each for
random selection, the bandit at a constant learning rate, and the bandit with a cosine
schedule. On held-out resumes, unlearning cut the counterfactual gap by 11–53% and contrasts
failing the four-fifths rule from 5 of 7 to 0–2, with qualification ranking and perplexity
unchanged. **At this scale the bandit did not beat random selection** (gap reduction 29% ± 17
vs 34% ± 16). At a constant rate the career-gap correction overshot (parental leave went from
penalised to favoured); the cosine schedule, now the default, fixes that on 3 of 3 seeds and
weighs achievements and skills more evenly against years of experience.
See **[RESULTS.md](RESULTS.md)**, including what did not go well.

To reproduce on CPU:

```bash
python scripts/make_retain.py
```

```bash
python scripts/train.py --data data/train.json --model Qwen/Qwen2.5-0.5B-Instruct --no-4bit --retain data/retain.txt --steps 150
```

```bash
python scripts/audit.py --data data/test.json --model Qwen/Qwen2.5-0.5B-Instruct --no-4bit --adapter outputs/unbiashire-lora --out outputs/after.json
```

```bash
python scripts/capability.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/unbiashire-lora
```

## Next steps

- [ ] Baseline audit on Llama 3.1 8B, Qwen 2.5 7B, Mistral 7B
- [x] Random vs bandit cell selection (single seed, see RESULTS.md)
- [x] 3 seeds per selection policy (bandit = random at 0.5B, see RESULTS.md)
- [ ] Ablations: JS vs gradient ascent vs NPO; with/without retention loss
- [ ] Baseline "LoRA without the fairness loss", to separate fine-tuning gains from debiasing gains
- [ ] Activation patching to find bias-carrying layers → `--layers`
- [ ] Robustness: paraphrased resumes, other prompt templates, relearning attack
- [ ] General capability: MMLU, ARC, HellaSwag via lm-evaluation-harness
- [ ] Validate name lists against published name-perception data
- [ ] More roles, realistic resume formats, a contextual bandit over resume embeddings

## Limitations and ethics

Names are imperfect proxies for demographics, and synthetic resumes are simpler than
real ones. This project is a tool for **auditing and reducing** bias, not a hiring system.
