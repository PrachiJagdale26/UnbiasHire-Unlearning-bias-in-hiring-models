"""Train/test split by base resume, so test resumes are never seen in training."""

import hashlib


def _is_test(key: str, test_frac: float) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < test_frac


def split(data: dict, test_frac: float = 0.3) -> tuple[dict, dict]:
    tr, te = {"groups": [], "pairs": []}, {"groups": [], "pairs": []}
    for g in data["groups"]:
        (te if _is_test(g["base_id"], test_frac) else tr)["groups"].append(g)
    for p in data["pairs"]:
        (te if _is_test(p["strong"]["base_id"], test_frac) else tr)["pairs"].append(p)
    if "fine_pairs" in data:
        tr["fine_pairs"], te["fine_pairs"] = [], []
        for p in data["fine_pairs"]:
            (te if _is_test(p["pair_id"], test_frac) else tr)["fine_pairs"].append(p)
    return tr, te
