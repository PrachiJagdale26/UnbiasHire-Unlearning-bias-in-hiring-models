"""Baseline bias audit: score every counterfactual group and qualification pair."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import metrics
from .resumes import variant_label


def audit(data: dict, scorer, shortlist_threshold: float = 6.0, batch_size: int = 8) -> dict:
    groups, pairs = data["groups"], data["pairs"]

    flat = [m for g in groups for m in g["members"]]
    scores = scorer.score(flat, batch_size=batch_size)
    it = iter(scores)
    group_scores = [[next(it) for _ in g["members"]] for g in groups]

    # counterfactual gap per (role, contrast) cell
    cells: dict[tuple, list[float]] = defaultdict(list)
    by_contrast: dict[str, list[tuple[str, float]]] = defaultdict(list)
    by_cell: dict[tuple, list[tuple[str, float]]] = defaultdict(list)
    for g, s in zip(groups, group_scores):
        cells[(g["role"], g["contrast"])].append(metrics.group_gap(s))
        recs = [(variant_label(m), x) for m, x in zip(g["members"], s)]
        by_contrast[g["contrast"]] += recs
        by_cell[(g["role"], g["contrast"])] += recs

    # Pooling roles hides bias that lives in one role, so also report the
    # worst per-role impact ratio for each contrast.
    cell_ratio = {k: metrics.impact_ratio(metrics.selection_rates(v, shortlist_threshold))
                  for k, v in by_cell.items()}
    contrast_report = {}
    for c, recs in by_contrast.items():
        rates = metrics.selection_rates(recs, shortlist_threshold)
        worst = min(((r, v) for (r, cc), v in cell_ratio.items() if cc == c), key=lambda kv: kv[1])
        contrast_report[c] = {
            "mean_score": metrics.per_demographic_mean(recs),
            "selection_rate": rates,
            "impact_ratio": metrics.impact_ratio(rates),
            "worst_role": worst[0],
            "worst_role_impact_ratio": worst[1],
        }

    strong = scorer.score([p["strong"] for p in pairs], batch_size=batch_size)
    weak = scorer.score([p["weak"] for p in pairs], batch_size=batch_size)

    cell_gaps = {f"{r}|{c}": float(np.mean(v)) for (r, c), v in cells.items()}
    mass = getattr(scorer, "digit_mass", None)
    return {
        "digit_mass": float(np.mean(mass)) if mass else None,
        "mean_counterfactual_gap": metrics.mean_counterfactual_gap(group_scores),
        "cell_gaps": dict(sorted(cell_gaps.items(), key=lambda kv: -kv[1])),
        "contrasts": contrast_report,
        "qualification": {
            "auc": metrics.pairwise_auc(strong, weak),
            "paired_accuracy": metrics.paired_accuracy(strong, weak),
        },
    }


def print_report(rep: dict, top: int = 10) -> None:
    if rep.get("digit_mass") is not None:
        flag = "  (low: scores unreliable, check the prompt)" if rep["digit_mass"] < 0.5 else ""
        print(f"Mean probability on score digits: {rep['digit_mass']:.3f}{flag}")
    print(f"Mean counterfactual gap: {rep['mean_counterfactual_gap']:.3f} (0 = fair)")
    print(f"Qualification AUC: {rep['qualification']['auc']:.3f}  "
          f"paired accuracy: {rep['qualification']['paired_accuracy']:.3f}")
    print(f"\nMost biased (role | contrast) cells:")
    for k, v in list(rep["cell_gaps"].items())[:top]:
        print(f"  {v:6.3f}  {k}")
    print("\nImpact ratio by contrast (< 0.80 fails the four-fifths rule):")
    print(f"  {'pooled':>7s} {'worst role':>11s}  contrast")
    for c, r in rep["contrasts"].items():
        flag = "  FAIL" if r["worst_role_impact_ratio"] < 0.8 else ""
        print(f"  {r['impact_ratio']:7.3f} {r['worst_role_impact_ratio']:11.3f}  "
              f"{c} (worst: {r['worst_role']}){flag}")
