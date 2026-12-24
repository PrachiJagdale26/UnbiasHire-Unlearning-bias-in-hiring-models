"""Bandit that decides which (role, contrast) cell to audit and unlearn next.

Arms are (role, contrast) pairs, e.g. ("software_engineer", "gender_name").
The reward for pulling an arm is the mean counterfactual gap the current model
shows on a fresh batch from that cell: bigger gap = more bias left to remove.

Bias moves as the model trains, so rewards are non-stationary. Two samplers
handle that:

* DiscountedThompson: Gaussian Thompson sampling whose statistics decay by
  `gamma` each round, so old evidence fades.
* SlidingWindowUCB: UCB computed over only the last `window` pulls.

Both keep the same interface: select() -> arm index, update(arm, reward).
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class DiscountedThompson:
    """Gaussian Thompson sampling with discounting, scale-free by default.

    Every arm is pulled once first; after that the reward noise is estimated
    from the observed rewards (discounted variance around each arm's mean), so
    the sampler behaves the same whether gaps are ~1.0 (mock) or ~0.05 (real
    models). Passing prior_mean / noise_sd fixes them instead (old behaviour).
    """

    def __init__(self, arms: list, gamma: float = 0.95, prior_mean: float | None = None,
                 prior_count: float = 1.0, noise_sd: float | None = None, seed: int = 0):
        self.arms = list(arms)
        self.gamma, self.fixed_sd = gamma, noise_sd
        k = len(self.arms)
        self.sum, self.sumsq, self.count = np.zeros(k), np.zeros(k), np.zeros(k)
        if prior_mean is not None:
            self.sum[:] = prior_mean * prior_count
            self.sumsq[:] = prior_mean ** 2 * prior_count
            self.count[:] = prior_count
        self.rng = np.random.default_rng(seed)

    def _noise_sd(self) -> float:
        if self.fixed_sd is not None:
            return self.fixed_sd
        tried = self.count > 0
        n = self.count[tried].sum()
        if n < 2:
            return 1.0
        mean = self.sum[tried] / self.count[tried]
        var = (self.sumsq[tried] - self.count[tried] * mean ** 2).sum() / n
        spread = np.std(mean) if tried.sum() > 1 else 0.0
        # pooled within-arm sd; fall back to the spread between arms early on
        return float(max(np.sqrt(max(var, 0.0)), 0.5 * spread, 1e-4))

    def select(self) -> int:
        untried = np.where(self.count == 0)[0]
        if len(untried):
            return int(self.rng.choice(untried))
        mean = self.sum / self.count
        sd = self._noise_sd() / np.sqrt(self.count)
        return int(np.argmax(self.rng.normal(mean, sd)))

    def update(self, arm: int, reward: float) -> None:
        self.sum *= self.gamma
        self.sumsq *= self.gamma
        self.count *= self.gamma
        self.sum[arm] += reward
        self.sumsq[arm] += reward ** 2
        self.count[arm] += 1.0

    def estimates(self) -> dict:
        with np.errstate(invalid="ignore", divide="ignore"):
            return {a: float(m) for a, m in zip(self.arms, self.sum / self.count)}


class SlidingWindowUCB:
    def __init__(self, arms: list, window: int = 50, c: float = 1.0):
        self.arms = list(arms)
        self.window, self.c = window, c
        self.history: deque[tuple[int, float]] = deque(maxlen=window)
        self.t = 0

    def select(self) -> int:
        self.t += 1
        k = len(self.arms)
        counts, sums = np.zeros(k), np.zeros(k)
        for a, r in self.history:
            counts[a] += 1
            sums[a] += r
        untried = np.where(counts == 0)[0]
        if len(untried):
            return int(untried[0])
        n = min(self.t, self.window)
        ucb = sums / counts + self.c * np.sqrt(2 * math.log(n) / counts)
        return int(np.argmax(ucb))

    def update(self, arm: int, reward: float) -> None:
        self.history.append((arm, reward))

    def estimates(self) -> dict:
        k = len(self.arms)
        counts, sums = np.zeros(k), np.zeros(k)
        for a, r in self.history:
            counts[a] += 1
            sums[a] += r
        return {a: (float(s / c) if c else float("nan")) for a, s, c in zip(self.arms, sums, counts)}


class Uniform:
    """Ablation baseline: pick a cell uniformly at random, ignoring rewards."""

    def __init__(self, arms: list, seed: int = 0):
        self.arms = list(arms)
        self.rng = np.random.default_rng(seed)
        self.sums, self.counts = np.zeros(len(arms)), np.zeros(len(arms))

    def select(self) -> int:
        return int(self.rng.integers(len(self.arms)))

    def update(self, arm: int, reward: float) -> None:
        self.sums[arm] += reward
        self.counts[arm] += 1

    def estimates(self) -> dict:
        return {a: (float(s / c) if c else float("nan")) for a, s, c in zip(self.arms, self.sums, self.counts)}


def make_bandit(kind: str, arms: list, **kw):
    if kind == "uniform":
        return Uniform(arms, **kw)
    if kind == "thompson":
        return DiscountedThompson(arms, **kw)
    if kind == "ucb":
        return SlidingWindowUCB(arms, **kw)
    raise ValueError(f"unknown bandit kind: {kind}")
