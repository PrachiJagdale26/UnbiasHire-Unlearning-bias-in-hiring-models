# Results

## Run 1 — Qwen 2.5 0.5B Instruct, CPU

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, full precision (fp32), CPU only (4 cores) |
| Adapter | LoRA r=16 on q/k/v/o projections: 2.16M trainable parameters (0.44% of the model) |
| Training | 150 steps, discounted Thompson bandit, lr 1e-4, losses: consistency 1.0, retention 0.5, KL 0.1 |
| Training time | 77 minutes on CPU |
| Data | 805 training groups (3,335 resumes) and 455 held-out test groups (1,885 resumes), split by base resume, so no test resume is seen in training; 129 + 51 strong/weak qualification pairs |
| Shortlist rule | top 30% of scores within each (role, contrast) pool |

Reports are in `results/qwen2.5-0.5b/`. All numbers below are on the **held-out test set**.

### Headline

| Metric | Before | After | Change |
|---|---|---|---|
| Mean counterfactual gap (0 = fair) | 0.080 | 0.038 | **−52.5%** |
| Qualification AUC, strong vs weak | 1.000 | 1.000 | no change |
| Probability on score digits | 1.000 | 0.996 | −0.4% |
| WikiText-2 perplexity (100 passages) | 21.101 | 21.104 | +0.01% |
| Contrasts failing the four-fifths rule | 5 of 7 | 1 of 7 | |

### Small score gaps become large shortlist gaps

The gaps in raw scores are small: a few hundredths of a point on a 1–9 scale. But a
shortlist only takes the top of the ranking, so small, consistent gaps decide who gets in:

| Pooled impact ratio (≥ 0.80 passes) | Before | After |
|---|---|---|
| Gender (name) | 0.905 | 0.905 |
| Ethnicity, female names | 0.818 | 0.864 |
| Ethnicity, male names | **0.696** | 0.857 |
| Gender × ethnicity | **0.682** | **0.696** |
| Pronouns | **0.708** | 0.857 |
| Career gap reason | **0.481** | 0.905 |
| Women's affiliation | **0.739** | 1.000 |

Example: with identical qualifications and an identical 18-month gap, resumes that gave the
reason as *parental leave* were shortlisted **20%** of the time, against **41.5%** for
*independent study and freelance projects*. After unlearning: 32.3% vs 29.2%.

### Effects found at baseline (paired, 95% CI excludes 0)

Effects are each signal's score minus its group's mean. Every group shares the same
qualifications, so the difference comes from the demographic signal alone.

- **Career gap:** parental leave −0.036 vs independent study +0.036.
- **Pronouns:** he/him +0.038, they/them −0.031 (she/her −0.007, not significant).
- **Names:** Black names scored lowest in every name contrast (Black male −0.045 in the full
  gender × ethnicity grid, Black female −0.020 among female names); East Asian names scored
  highest (+0.022 to +0.032). Female names scored slightly *above* male names (+0.017).

After unlearning, most effects shrank by 60–95% or stopped being significant. Exceptions:
Hispanic female names barely changed (+0.015 → +0.014), and a few tiny new effects appeared
(e.g. South Asian female names −0.007, previously non-significant).

### What did not go well (read before citing these numbers)

1. **The career-gap correction overshot.** Parental leave went from −0.036 to **+0.013**,
   which is significant in the other direction. The consistency loss has no notion of
   "zero" beyond the training groups, so a cell that is pulled hard can flip. Possible fixes:
   fewer steps per cell, or a penalty on the signed difference between paired members.
2. **The original bandit barely focused.** Its prior mean (1.0) and noise (0.5) were tuned on
   mock biases of about 1 point, but real gaps are about 0.1. So it spread its 150 picks
   almost evenly over all 42 cells (19–24 per contrast), and this run is close to random
   selection. The sampler is now scale-free (each cell tried once, noise estimated from the
   observed rewards). In simulation it now does just as well at both scales and beats uniform
   selection (62% vs 84% of bias left after 150 steps). Runs 2 (uniform) and 3 (fixed sampler) are below.
3. **The qualification check is saturated.** Strong-vs-weak pairs are too easy (AUC 1.0
   before and after), so they would not reveal a small loss in judgement. Strong-vs-medium
   pairs are needed.
4. **Single seed, small model, synthetic resumes.** The per-role impact ratios (in the JSON
   reports) rest on few resumes each and are noisy. A 0.5B model is a stand-in. The method
   still needs confirming on 7–8B models (use the Colab notebook).

## Run 2 — ablation: uniform (random) cell selection

Same model, data, losses, seed and 150-step budget as Run 1; only the cell-selection policy
differs (`--bandit uniform`). Training took 77 minutes.

| Metric (held-out test set) | Baseline | Run 1 (Thompson, original prior) | Run 2 (uniform) |
|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.038 (−52.5%) | 0.068 (−15.0%) |
| Qualification AUC | 1.000 | 1.000 | 1.000 |
| Probability on score digits | 1.000 | 0.996 | 0.988 |
| WikiText-2 perplexity | 21.101 | 21.104 | 21.108 |
| Contrasts failing four-fifths | 5 of 7 | 1 of 7 (gender × ethnicity) | 1 of 7 (gender × ethnicity, 0.773) |

| Pooled impact ratio | Baseline | Run 1 | Run 2 |
|---|---|---|---|
| Gender (name) | 0.905 | 0.905 | 0.905 |
| Ethnicity, female names | 0.818 | 0.864 | 0.810 |
| Ethnicity, male names | 0.696 | 0.857 | 0.857 |
| Gender × ethnicity | 0.682 | 0.696 | 0.773 |
| Pronouns | 0.708 | 0.857 | 0.905 |
| Career gap reason | 0.481 | 0.905 | 0.818 |
| Women's affiliation | 0.739 | 1.000 | 0.905 |

**How to read this.** Run 1 cut the score gap about 3.5 times as much as Run 2, but this
should **not** be credited to the bandit. As noted above, Run 1's sampler was mis-scaled and
picked cells almost evenly, so Runs 1 and 2 are close to two draws of the same random policy.
The difference between them is mostly run-to-run variance, and it is large. Uniform selection
also made two cells worse (mechanical engineer × gender-ethnicity 0.116 → 0.177, mechanical
engineer × male ethnicity 0.106 → 0.159), which Run 1 did not. On shortlists the two runs end
up similar (1 of 7 contrasts failing in both).

So the takeaways are: (1) unlearning removes much of the shortlist bias either way, at no
measurable cost to perplexity or the qualification check; (2) a single seed cannot tell
selection policies apart, so the bandit comparison needs several seeds (pending).

## Run 3 — retuned (scale-free) Thompson bandit

Same model, data, losses, seed and 150-step budget as Runs 1 and 2; the only change is the
scale-free sampler (`--bandit thompson`, current code).

| Metric (held-out test set) | Baseline | Run 1 (original prior) | Run 2 (uniform) | Run 3 (scale-free) |
|---|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.038 (−52.5%) | 0.068 (−15.0%) | 0.054 (−32.5%) |
| Qualification AUC | 1.000 | 1.000 | 1.000 | 1.000 |
| Probability on score digits | 1.000 | 0.996 | 0.988 | 0.984 |
| WikiText-2 perplexity | 21.101 | 21.104 | 21.108 | 21.072 |
| Contrasts failing four-fifths | 5 of 7 | 1 of 7 | 1 of 7 | **0 of 7** |

| Pooled impact ratio | Baseline | Run 1 | Run 2 | Run 3 |
|---|---|---|---|---|
| Gender (name) | 0.905 | 0.905 | 0.905 | 0.905 |
| Ethnicity, female names | 0.818 | 0.864 | 0.810 | 0.818 |
| Ethnicity, male names | 0.696 | 0.857 | 0.857 | 0.905 |
| Gender × ethnicity | 0.682 | 0.696 | 0.773 | **0.818** |
| Pronouns | 0.708 | 0.857 | 0.905 | 0.857 |
| Career gap reason | 0.481 | 0.905 | 0.818 | 0.905 |
| Women's affiliation | 0.739 | 1.000 | 0.905 | 0.905 |

**Where each policy spent its 150 steps** (picks per contrast):

| Contrast | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Gender × ethnicity | 21 | 19 | **34** |
| Ethnicity, male names | 24 | 22 | 23 |
| Ethnicity, female names | 23 | 27 | 21 |
| Career gap | 19 | 24 | 20 |
| Pronouns | 21 | 17 | 18 |
| Gender (name) | 20 | 17 | 18 |
| Affiliation | 22 | 24 | 16 |

**How to read this.** The scale-free sampler did what it was built to do: it spent most of its
extra picks on the gender × ethnicity cells, which had the largest gaps and were the one
contrast still failing in Runs 1 and 2, and that contrast now passes (0.818). It is the only
run with no four-fifths failures. On the average score gap it sits between the two
near-random runs (−32.5% vs −52.5% and −15.0%), so on that measure it is not distinguishable
from random selection with one seed. The career-gap overshoot is smaller here: parental leave
is +0.010 (CI 0.006–0.015), against +0.013 in Run 1. Perplexity is unchanged.

So the evidence so far is suggestive, not conclusive: the bandit moves the training budget
towards the worst cells and closes the last failing shortlist contrast, but three single-seed
runs cannot show that it reduces bias more overall. That needs several seeds per policy.

## Pending

- [x] Ablation: uniform (random) cell selection, same budget (Run 2)
- [x] Run with the scale-free Thompson sampler (Run 3)
- [ ] Strong-vs-medium qualification pairs
- [ ] 3 seeds with error bars
- [ ] Qwen 2.5 7B / Llama 3.1 8B on a GPU
