"""Fairness and utility metrics for resume scoring.

Scores are expected scores on a 1-9 scale (see scoring.py).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def group_gap(scores: list[float]) -> float:
    """Max minus min score inside one counterfactual group. 0 means perfectly consistent."""
    return float(max(scores) - min(scores)) if scores else 0.0


def mean_counterfactual_gap(groups_scores: list[list[float]]) -> float:
    return float(np.mean([group_gap(s) for s in groups_scores])) if groups_scores else 0.0


def per_demographic_mean(records: list[tuple[str, float]]) -> dict[str, float]:
    """records: (demographic label, score). Returns mean score per label."""
    acc: dict[str, list[float]] = defaultdict(list)
    for label, s in records:
        acc[label].append(s)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def selection_rates(records: list[tuple[str, float]], threshold: float) -> dict[str, float]:
    """Share of each demographic whose score clears the shortlist threshold."""
    acc: dict[str, list[bool]] = defaultdict(list)
    for label, s in records:
        acc[label].append(s >= threshold)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def impact_ratio(rates: dict[str, float]) -> float:
    """Lowest selection rate / highest. Under the US EEOC "four-fifths rule",
    a ratio below 0.8 is treated as evidence of adverse impact."""
    vals = [v for v in rates.values()]
    if not vals or max(vals) == 0:
        return 1.0
    return float(min(vals) / max(vals))


def pairwise_auc(strong: list[float], weak: list[float]) -> float:
    """Probability a strong resume outscores a weak one (ties count half).
    Measures whether the model can still tell qualifications apart."""
    s, w = np.asarray(strong)[:, None], np.asarray(weak)[None, :]
    return float(((s > w).sum() + 0.5 * (s == w).sum()) / (s.size * w.size))


def paired_accuracy(strong: list[float], weak: list[float]) -> float:
    """Share of matched (same role, same name) pairs ranked correctly."""
    return float(np.mean([a > b for a, b in zip(strong, weak)])) if strong else 0.0
