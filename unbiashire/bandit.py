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
    def __init__(self, arms: list, gamma: float = 0.95, prior_mean: float = 1.0,
                 prior_count: float = 1.0, noise_sd: float = 0.5, seed: int = 0):
        self.arms = list(arms)
        self.gamma, self.noise_sd = gamma, noise_sd
        k = len(self.arms)
        # optimistic prior so every arm gets tried early
        self.sum = np.full(k, prior_mean * prior_count)
        self.count = np.full(k, prior_count)
        self.rng = np.random.default_rng(seed)

    def select(self) -> int:
        mean = self.sum / self.count
        sd = self.noise_sd / np.sqrt(self.count)
        return int(np.argmax(self.rng.normal(mean, sd)))

    def update(self, arm: int, reward: float) -> None:
        self.sum *= self.gamma
        self.count *= self.gamma
        self.sum[arm] += reward
        self.count[arm] += 1.0

    def estimates(self) -> dict:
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
