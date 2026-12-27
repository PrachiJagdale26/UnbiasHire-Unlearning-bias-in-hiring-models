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

So the evidence from this single run was suggestive, not conclusive (Run 4 below settles it): the bandit moves the training budget
towards the worst cells and closes the last failing shortlist contrast, but three single-seed
runs cannot show that it reduces bias more overall. That needs several seeds per policy.

## Run 4 — three seeds per selection policy

Runs 2 and 3 repeated with seeds 1 and 2 (`--seed`, which changes batch sampling, LoRA
initialisation and the bandit's draws), so each policy has 3 runs. Everything else is
unchanged. Values are mean ± standard deviation over the 3 seeds; the full table, including
per-contrast ratios, is in `results/qwen2.5-0.5b/seeds.md`.

| Metric (held-out test set) | Baseline | Uniform (n=3) | Scale-free Thompson (n=3) |
|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.053 ± 0.013 | 0.057 ± 0.013 |
| Gap reduction | – | 33.8% ± 16.2 | 29.2% ± 16.6 |
| Contrasts failing four-fifths (of 7) | 5 | 1.33 ± 0.58 | 1.00 ± 1.00 |
| Qualification AUC | 1.000 | 1.000 | 1.000 |
| Probability on score digits | 1.000 | 0.980 ± 0.021 | 0.989 ± 0.007 |
| WikiText-2 perplexity | 21.101 | 21.094 ± 0.013 | 21.077 ± 0.004 |
| Picks on gender × ethnicity (of 150) | – | 19.7 ± 6.0 | 33.3 ± 2.1 |

Per-seed mean gap: uniform 0.068, 0.046, 0.046; Thompson 0.054, 0.045, 0.071.

| Run | Contrasts failing four-fifths | Parental-leave effect (95% CI) |
|---|---|---|
| Uniform, seed 0 | gender × ethnicity | −0.024 (−0.032, −0.016) |
| Uniform, seed 1 | ethnicity, female names | +0.018 (0.013, 0.022) |
| Uniform, seed 2 | gender × ethnicity, pronouns | +0.007 (0.003, 0.012) |
| Thompson, seed 0 | none | +0.010 (0.006, 0.015) |
| Thompson, seed 1 | gender × ethnicity | +0.016 (0.009, 0.023) |
| Thompson, seed 2 | ethnicity, male names; gender × ethnicity | +0.019 (0.011, 0.027) |

**Conclusion: at this budget the bandit does not beat random cell selection.** The two
policies are within one standard deviation of each other on every measure, and the
seed-to-seed spread (±16 points of gap reduction) is far larger than any difference between
them. Run 3's 0-of-7 result was a favourable seed: the other two Thompson seeds fail one and
two contrasts.

The bandit does change *where* training goes: it consistently spends about 70% more steps on
the gender × ethnicity cells. But that does not fix them: gender × ethnicity still fails in
2 of 3 runs under both policies (0.773 vs 0.788 on average). Likely reasons, to test next:
the reward (training-batch gap) is a noisy, small signal at 0.5B, so the sampler mostly
chases noise; the intersectional cells compare 10 names at once and may need more than
~33 steps; and 150 steps over 42 cells leaves little budget to reallocate.

What *is* robust across all 6 runs: unlearning lowers the counterfactual gap (by 11–44%),
cuts four-fifths failures from 5 to 0–2, and leaves perplexity and the qualification check
unchanged. Also robust, and a problem: the career-gap correction **overshoots in 5 of 6
runs**, turning a parental-leave penalty into a small, significant advantage. This needs a
fix (e.g. a penalty on the signed difference, or stopping a cell once its gap is near zero).

## Run 5 — fixing the career-gap overshoot

**Diagnosis.** Two checks, on the 115 career-gap *training* groups:

1. The overshoot is there in training too: parental leave goes from −0.036 to +0.008 after
   the seed-2 Thompson run (+0.019 on the test set), so it is an optimisation problem, not
   only a generalisation one.
2. It is not spillover from the other, female-coded contrasts: 50 steps of training on every
   contrast *except* career gap left parental leave at −0.044 (CI −0.052, −0.036), slightly
   more penalised than before.

So the career-gap updates themselves push past zero. Adam takes roughly constant-size steps
whatever the remaining gap, and its momentum keeps moving the weights for several steps after
each career-gap batch. The new per-member score log also shows that the signal inside a batch
is very noisy: the parental-leave difference in single training batches ranged from −0.16 to
+0.17, against a true effect of 0.036.

**Fix tested:** `--lr-schedule cosine`, a 10-step linear warmup, then cosine decay to 10% of
the learning rate, so the last updates are small. Same seed (2), bandit and budget as the
worst-overshooting run.

| Metric (held-out test set) | Baseline | Constant rate, seed 2 | Cosine schedule, seed 2 |
|---|---|---|---|
| Parental-leave effect (95% CI) | −0.036 (−0.041, −0.030) | +0.019 (0.011, 0.027) | **−0.007 (−0.015, −0.000)** |
| Career-gap impact ratio | 0.481 | 0.905 | 0.905 |
| Mean counterfactual gap | 0.080 | 0.071 | 0.063 |
| Contrasts failing four-fifths | 5 of 7 | 2 of 7 | 2 of 7 |
| Probability on score digits | 1.000 | 0.986 | 0.957 |
| Qualification AUC | 1.000 | 1.000 | 1.000 |
| WikiText-2 perplexity | 21.101 | 21.077 | 21.097 |

**Reading.** With the decaying rate, parental leave ends close to neutral (−0.007, borderline
significant) instead of flipping to an advantage, the career-gap shortlist ratio stays at
0.905, and the overall gap is a little lower. Two cautions: this is one seed, and earlier runs
show that the sign at the end of training varies between seeds (one constant-rate run ended at
−0.024); and the probability on score digits dropped to 0.957, the lowest of any run, which
should be watched. More seeds are needed before making the schedule the default. If the
overshoot returns, the next step is more career-gap groups per step, so each update sees an
average effect instead of two noisy resumes.

## Run 6 — cosine schedule on three seeds, and finer qualification checks

The cosine schedule from Run 5 was rerun on seeds 0 and 1 (same Thompson bandit, 150 steps,
same data), giving three cosine seeds to set against the three constant-rate seeds of Run 4.
Full table: [`results/qwen2.5-0.5b/cosine_vs_constant.md`](results/qwen2.5-0.5b/cosine_vs_constant.md).

**Career-gap overshoot: fixed on all three seeds.**

| Parental-leave effect on test (95% CI) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Baseline | −0.036 (−0.041, −0.030) | | |
| Constant rate | +0.010 (0.006, 0.015) | +0.016 (0.009, 0.023) | +0.019 (0.011, 0.027) |
| Cosine schedule | **−0.012** (−0.019, −0.006) | **−0.001** (−0.008, 0.006) | **−0.007** (−0.015, −0.000) |

At a constant rate every Thompson seed flipped the penalty into a significant advantage for
parental leave. With the cosine schedule no seed does: all three end between −0.012 and
−0.001, i.e. the original penalty is cut by 67–97% without overshooting. The career-gap
shortlist ratio is 0.905 on all three seeds.

**Everything else (mean ± sd over 3 seeds).**

| Metric | Baseline | Constant rate | Cosine schedule |
|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.057 ± 0.013 | 0.061 ± 0.006 |
| Gap reduction, % | – | 29.2 ± 16.6 | 23.4 ± 7.4 |
| Contrasts failing four-fifths (of 7) | 5 | 1.00 ± 1.00 | 1.33 ± 1.15 |
| Probability on score digits | 1.000 | 0.989 ± 0.007 | 0.972 ± 0.019 |
| WikiText-2 perplexity | 21.101 | 21.077 ± 0.004 | 21.082 ± 0.013 |

The overall gap reduction is not significantly different (the constant-rate spread is more
than twice as wide), and perplexity is unchanged. The cost is a lower probability on score
digits (0.957–0.993 vs 0.984–0.997): the model still answers with a digit 96% of the time or
more, but this is the number to watch at larger scale.

**Finer qualification checks.** The strong-vs-weak AUC is 1.000 for every run, so it can no
longer tell runs apart. Two harder checks were added on the test set (`--add-fine`):

* *Tier AUC*: strong vs medium and medium vs weak resumes within a role. Baseline 0.966 (worst
  role 0.893) and 0.956; about 1.0 after every run, so unlearning does not blur the tiers.
* *Fine pairs*: 219 pairs of the same medium resume where one copy is better in exactly one way
  (+3 years, +1 achievement or +2 skills). Accuracy = how often the better copy scores higher.

| Fine pairs (mean margin, 3 seeds) | Baseline | Constant rate | Cosine schedule |
|---|---|---|---|
| Accuracy, all pairs | 0.945 | 0.998 | 0.998 |
| +3 years | +0.146 | +1.333 ± 1.117 | +1.277 ± 0.471 |
| +1 achievement | +0.211 | +0.331 ± 0.214 | **+0.792 ± 0.246** |
| +2 skills | +0.142 | +0.252 ± 0.118 | **+0.901 ± 0.168** |

Both schedules make the model more decisive (the retention hinge pushes scores apart), and
both reach near-perfect accuracy. The difference is what they reward: at a constant rate the
gain is mostly on years of experience (in two of three seeds the years margin is 6–9× the
skills margin), while with the cosine schedule achievements and skills are weighted about as
much as years, on every seed. Achievement and skills margins do not overlap between the two
schedules across seeds.

**Decision.** The cosine schedule is now the default (`UnlearnConfig.lr_schedule` and
`scripts/train.py --lr-schedule`). It fixes the overshoot on 3 of 3 seeds, gives more balanced
qualification judgements, and costs no measurable gap reduction or perplexity. `--lr-schedule
constant` reproduces Runs 1–4.

## Pending

- [x] Career-gap overshoot: cosine schedule fixes it on 3 of 3 seeds; now the default (Run 6)
- [ ] Bandit at a larger budget / larger model, where the reward signal is less noisy
- [x] Ablation: uniform (random) cell selection, same budget (Run 2)
- [x] Run with the scale-free Thompson sampler (Run 3)
- [x] Strong-vs-medium tier AUC and one-difference fine pairs (Run 6)
- [x] 3 seeds with error bars (Run 4)
- [ ] Qwen 2.5 7B / Llama 3.1 8B on a GPU (cosine schedule, fine pairs): notebook ready, `notebooks/gpu_run.ipynb`
- [ ] Denoised bandit reward from a fixed validation set
- [ ] Watch the probability on score digits (0.957 on one cosine seed)
