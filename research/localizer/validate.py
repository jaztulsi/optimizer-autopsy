"""Does the localizer separate spikes from normal steps (AUC), and do its selections agree across seeds (Jaccard)?

Input rows are `pipeline.summary_stats` plus `label`, `seed` and `kind`. It only reports: no pass/fail gate here.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def auc(pos, neg) -> float | None:
    """P(random pos > random neg) + 0.5 P(tie); None if either side is empty."""
    p = np.asarray([x for x in pos if x is not None and np.isfinite(x)], dtype=np.float64)
    n = np.asarray([x for x in neg if x is not None and np.isfinite(x)], dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return None
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (p.size * n.size))


def jaccard(a, b) -> float:
    """|a & b| / |a | b|; 1 for two empty sets."""
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def separation(rows, stat) -> dict:
    """AUC of `stat` for spikes vs normal steps, pooled and per seed."""

    def split(rs):
        return [r[stat] for r in rs if r["label"] == "spike"], [r[stat] for r in rs if r["label"] == "normal"]

    pos, neg = split(rows)
    per_seed = {}
    for seed in sorted({r["seed"] for r in rows}):
        sp, nm = split([r for r in rows if r["seed"] == seed])
        per_seed[seed] = {"auc": auc(sp, nm), "n_spike": len(sp), "n_normal": len(nm)}
    return {"stat": stat, "auc": auc(pos, neg), "n_spike": len(pos), "n_normal": len(neg), "per_seed": per_seed}


def selection_agreement(rows) -> dict:
    """Mean pairwise Jaccard of `selected` across spikes, grouped by spike `kind`."""
    out = {}
    for kind in sorted({r.get("kind") for r in rows if r["label"] == "spike"}, key=str):
        sel = [r["selected"] for r in rows if r["label"] == "spike" and r.get("kind") == kind]
        pairs = [jaccard(a, b) for a, b in combinations(sel, 2)]
        out[str(kind)] = {
            "n_spikes": len(sel),
            "mean_jaccard": float(np.mean(pairs)) if pairs else None,
            "empty_selections": sum(1 for s in sel if not s),
        }
    return out


def report(rows, stats=("psi_k", "max_score", "max_drift_ratio")) -> dict:
    """Separation for each statistic plus selection agreement."""
    return {
        "n_rows": len(rows),
        "separation": {s: separation(rows, s) for s in stats},
        "selection_agreement": selection_agreement(rows),
    }
