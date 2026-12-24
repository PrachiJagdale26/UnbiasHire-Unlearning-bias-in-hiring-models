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
   selection (62% vs 84% of bias left after 150 steps). A real run with the fixed sampler is
   pending; the uniform ablation is Run 2 below.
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

## Pending

- [x] Ablation: uniform (random) cell selection, same budget (Run 2)
- [ ] Run with the scale-free Thompson sampler
- [ ] Strong-vs-medium qualification pairs
- [ ] 3 seeds with error bars
- [ ] Qwen 2.5 7B / Llama 3.1 8B on a GPU
