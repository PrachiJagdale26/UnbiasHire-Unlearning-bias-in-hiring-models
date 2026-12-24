"""CPU simulation: does the bandit find planted bias faster than uniform sampling?

Each pull of a biased cell "unlearns" part of its bias (bias *= 1 - rate), like
a training step would. We compare how fast total bias falls under each policy.

python scripts/simulate_bandit.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unbiashire.bandit import make_bandit  # noqa: E402
from unbiashire.resumes import CONTRASTS, ROLES  # noqa: E402


def run(policy: str, steps=300, rate=0.05, noise=0.1, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    arms = [(r, c) for r in ROLES for c in CONTRASTS]
    bias = np.full(len(arms), 0.05)
    for i in rng.choice(len(arms), 5, replace=False):  # 5 strongly biased cells
        bias[i] = rng.uniform(0.8, 1.5)
    bias *= scale
    noise *= scale
    start = bias.sum()
    bandit = make_bandit(policy, arms) if policy != "uniform" else None
    curve = []
    for _ in range(steps):
        a = bandit.select() if bandit else int(rng.integers(len(arms)))
        reward = max(0.0, bias[a] + rng.normal(0, noise))  # observed gap
        if bandit:
            bandit.update(a, reward)
        bias[a] *= 1 - rate
        curve.append(bias.sum() / start)
    return np.array(curve)


# scale 1.0 = mock-sized gaps; 0.1 = gaps the size seen on real models
for scale in [1.0, 0.1]:
    print(f"\nbias scale {scale}: policy, remaining bias after 50 / 150 / 300 steps")
    for p in ["uniform", "ucb", "thompson"]:
        c = np.mean([run(p, seed=s, scale=scale) for s in range(20)], axis=0)
        print(f"  {p:10s} {c[49]:.3f} / {c[149]:.3f} / {c[299]:.3f}")
