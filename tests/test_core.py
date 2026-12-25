import random
import sys, os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unbiashire import metrics
from unbiashire.audit import audit
from unbiashire.bandit import make_bandit
from unbiashire.resumes import CONTRASTS, counterfactual_group, generate_dataset, make_base
from unbiashire.scoring import MockScorer
from unbiashire.split import split


def _strip_demographics(text: str, name: str) -> list[str]:
    drop = ("Pronouns:", "- Career break", "- Member,")
    return [l for l in text.splitlines() if l != name and not l.startswith(drop)]


@pytest.mark.parametrize("contrast", list(CONTRASTS))
def test_counterfactuals_change_only_demographics(contrast):
    base = make_base("software_engineer", "medium", random.Random(1), "b0")
    group = counterfactual_group(base, contrast)
    assert len(group) == len(CONTRASTS[contrast]) >= 2
    cores = {tuple(_strip_demographics(r.text, r.name)) for r in group}
    assert len(cores) == 1, "qualifications must be identical inside a group"
    assert len({r.text for r in group}) == len(group), "variants must actually differ"


def test_split_has_no_leakage():
    tr, te = split(generate_dataset(3, 0))
    assert {g["base_id"] for g in tr["groups"]}.isdisjoint({g["base_id"] for g in te["groups"]})


def test_metrics():
    assert metrics.group_gap([5, 6.5, 5.5]) == 1.5
    assert metrics.impact_ratio({"a": 0.4, "b": 0.8}) == 0.5
    assert metrics.pairwise_auc([8, 9], [2, 3]) == 1.0
    assert metrics.pairwise_auc([5], [5]) == 0.5


@pytest.mark.parametrize("kind", ["thompson", "ucb"])
def test_bandit_finds_biased_arm(kind):
    arms = list(range(10))
    b = make_bandit(kind, arms)
    rng = np.random.default_rng(0)
    pulls = np.zeros(10)
    for _ in range(300):
        a = b.select()
        pulls[a] += 1
        b.update(a, (1.5 if a == 7 else 0.1) + rng.normal(0, 0.1))
    assert pulls.argmax() == 7


def test_audit_recovers_planted_bias():
    data = generate_dataset(4, 0)
    scorer = MockScorer(bias={("nurse", "male"): -1.0})
    rep = audit(data, scorer)
    top = next(iter(rep["cell_gaps"]))
    assert top.startswith("nurse|")
    assert rep["qualification"]["auc"] > 0.95
    fair = audit(data, MockScorer())
    assert fair["mean_counterfactual_gap"] < rep["mean_counterfactual_gap"]


def test_losses():
    torch = pytest.importorskip("torch")
    from unbiashire.unlearn import consistency_loss, retention_loss
    same = torch.log_softmax(torch.randn(1, 9), -1).repeat(3, 1)
    assert consistency_loss(torch, same).abs() < 1e-6
    diff = torch.log_softmax(torch.randn(3, 9) * 3, -1)
    assert consistency_loss(torch, diff) > 0
    assert retention_loss(torch, torch.tensor([8.0]), torch.tensor([3.0]), 2.0) == 0


def test_lr_schedule():
    from unbiashire.unlearn import UnlearnConfig, lr_factor
    c = UnlearnConfig(lr_schedule="constant", steps=100)
    assert all(lr_factor(c, u, 100) == 1.0 for u in range(100))
    c = UnlearnConfig(lr_schedule="cosine", steps=100, warmup_steps=10, min_lr_frac=0.1)
    f = [lr_factor(c, u, 100) for u in range(100)]
    assert f[0] < f[5] < f[9] < f[10] == 1.0          # warmup rises to the full rate
    assert all(a >= b for a, b in zip(f[10:], f[11:]))  # then never increases
    assert abs(f[-1] - 0.1) < 0.01                     # and ends near min_lr_frac


def test_fine_pairs_differ_in_one_way():
    import difflib
    from unbiashire.resumes import generate_dataset
    d = generate_dataset(n_bases_per_cell=2, seed=0, n_fine_per_kind=3)
    assert len(d["fine_pairs"]) == 6 * 3 * 3
    for p in d["fine_pairs"]:
        b, w = p["better"], p["worse"]
        assert b["name"] == w["name"] and b["tier"] == w["tier"] == "medium"
        changed = [l for l in difflib.ndiff(w["text"].splitlines(), b["text"].splitlines()) if l[:1] in "+-"]
        if p["kind"] == "years":
            assert len(changed) == 4                      # summary + experience line, old and new
        elif p["kind"] == "achievement":
            assert len(changed) == 1 and changed[0].startswith("+   *")
        else:
            assert len(changed) == 2 and changed[1].count(",") == changed[0].count(",") + 2


def test_fine_pairs_leave_rest_unchanged_and_are_scored():
    from unbiashire.audit import audit, fine_report
    from unbiashire.resumes import generate_dataset
    a = generate_dataset(n_bases_per_cell=2, seed=0, n_fine_per_kind=0)
    b = generate_dataset(n_bases_per_cell=2, seed=0, n_fine_per_kind=3)
    assert a["groups"] == b["groups"] and a["pairs"] == b["pairs"]
    tr, te = split(b, 0.3)
    assert len(tr["fine_pairs"]) + len(te["fine_pairs"]) == len(b["fine_pairs"])
    rep = audit(b, MockScorer())
    fr = rep["qualification"]["fine"]
    assert set(fr) == {"years", "achievement", "skills", "all"} and fr["all"]["n"] == 54
    # the mock ignores within-tier detail, so it must look like chance, not like a pass
    assert 0.2 < fr["all"]["accuracy"] < 0.8
    r = fine_report({"kinds": ["years"] * 3, "roles": ["nurse"] * 3, "better": [6, 6, 5], "worse": [5, 5, 5]})
    assert r["years"]["accuracy"] == (1 + 1 + 0.5) / 3
