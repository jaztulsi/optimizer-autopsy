"""Benign or malignant from free dose stats alone, with Prop 3's phase-boundary features and a one-split stump.
Exploratory, not preregistered.

    python -m research.theory.triage_from_stats results/mi300x_2026-12-19/prereg_v3

Rows: every planted dose arm Px<c> (c = 1 and the cell's two high doses) of the 8 prereg-v3 dose instances in
`fit_kernel.CELLS`, for every seed `fit_kernel.cell` uses. Label: malignant if Y(none) = val(Px<c>) - val(B*) at the
last probe exceeds the noise floor 2 sigma_chaos (prereg-v3's D_MIN; sigma from that run's w-channel placebos); a
diverged arm (prereg_v3.Worst) is malignant. `research/repair/triage.py`'s 0.01-nat label is scored too.
The last probe is 19 to 999 steps after the spike, depending on the cell: no cell has a 300-step probe, so "self-heals
within the window" means within that cell's window, and the window differs between cells.

Features (no fork, no curvature; computable at the spike):
  - log(x_bar / x_c), log(x_q50 / x_c), log(x_q90 / x_c): the dose against Prop 3's phase boundary
    x_c = ((1-b1)/(1-r))^2, r = b1/sqrt(b2) (1.70 at 0.9, 0.95);
  - mem_left = steps left x (1 - b2): the effective horizon in v-memories.
The pre-spike baseline rho0 (Prop 2) is not logged in the prereg-v3 dose arms (only in the head-to-head files), so it
is left out. The step index and betas enter only through x_c and mem_left.

Stump: the one (feature, threshold, side) with the best training accuracy; leave-one-seed-out (seeds 1-7, every cell's
row for that seed held out together). It counts as a result only if it beats the majority-class rule scored the same
way; otherwise it is reported as a negative result. CPU test: research/tests/test_coarse_dose.py.
"""

from __future__ import annotations

import itertools
import math
import sys

from research.analysis import prereg_v3 as pv
from research.repair.triage import THRESHOLD
from research.theory.coarse_dose_kernel import doses, seeds
from research.theory.fit_kernel import CELLS

FEATURES = ("log_xbar_xc", "log_q50_xc", "log_q90_xc", "mem_left")


def x_c(b1, b2):
    return ((1 - b1) / (1 - b1 / math.sqrt(b2))) ** 2


def dataset(runs: dict) -> list[dict]:
    """[{cell, c, seed, x: [features], y_none, floor}]; arms with a missing dose, Y or sigma are dropped."""
    rows = []
    for label, (name, b1, b2, horizon, cs) in CELLS.items():
        for k, res in seeds(runs, name):
            sigma = pv.floor(res)["sigma"]
            for c in (1, *cs):
                got, y = doses(res, f"Px{c:g}"), pv._y(res, f"Px{c:g}")
                if not sigma or got is None or not isinstance(y, float):  # None, undefined or Diverged (B*)
                    continue
                xbar, (_, q50, q90) = got
                xc = x_c(b1, b2)
                x = [math.log(xbar / xc), math.log(q50 / xc), math.log(q90 / xc), horizon * (1 - b2)]
                y_none = math.inf if isinstance(y, pv.Worst) else y
                rows.append({"cell": label, "c": c, "seed": k, "x": x, "y_none": y_none, "floor": pv.D_MIN * sigma})
    return rows


def stump(X, y) -> dict:
    """Best training-accuracy rule `side * (x[j] - t) > 0 -> malignant`; the constant majority rule if none beats it.
    Ties keep the first found (feature order, then threshold)."""
    n1 = sum(y)
    best = {"j": None, "t": None, "side": 1 if 2 * n1 >= len(y) else -1, "acc": max(n1, len(y) - n1) / len(y)}
    for j in range(len(FEATURES)):
        vals = sorted({r[j] for r in X})
        for t in ((a + b) / 2 for a, b in zip(vals, vals[1:])):
            for side in (1, -1):
                acc = sum((side * (r[j] - t) > 0) == bool(lab) for r, lab in zip(X, y)) / len(y)
                if acc > best["acc"]:
                    best = {"j": j, "t": t, "side": side, "acc": acc}
    return best


def predict(rule, r) -> int:
    return int(rule["side"] > 0) if rule["j"] is None else int(rule["side"] * (r[rule["j"]] - rule["t"]) > 0)


def loso(rows, label) -> dict:
    """Leave-one-seed-out accuracy and confusion matrix of the stump and of the majority rule, for labels
    `label(row) -> 0/1`."""
    X, y, g = [r["x"] for r in rows], [label(r) for r in rows], [r["seed"] for r in rows]
    out = {"n": len(y), "malignant": sum(y), "seeds": sorted(set(g))}
    if len(out["seeds"]) < 2 or len(set(y)) < 2:
        return out | {"testable": False}
    cm, hits_base, rules = [[0, 0], [0, 0]], 0, {}
    for s in out["seeds"]:
        tr = [i for i in range(len(y)) if g[i] != s]
        rule = stump([X[i] for i in tr], [y[i] for i in tr])
        base = int(2 * sum(y[i] for i in tr) >= len(tr))
        rules[s] = rule
        for i in (i for i in range(len(y)) if g[i] == s):
            cm[y[i]][predict(rule, X[i])] += 1
            hits_base += y[i] == base
    acc = (cm[0][0] + cm[1][1]) / len(y)
    full = stump(X, y)
    return out | {
        "testable": True,
        "acc": acc,
        "acc_majority": hits_base / len(y),
        "confusion": cm,  # rows: true benign, malignant; columns: predicted benign, malignant
        "rule": full,
        "fold_features": sorted({"constant" if r["j"] is None else FEATURES[r["j"]] for r in rules.values()}),
        "beats_majority": acc > hits_base / len(y),
    }


def score(runs: dict) -> dict:
    """Both labels, on the 7-seed cells (the cells with a seed 7: E1) and on all cells."""
    rows = dataset(runs)
    seven = {r["cell"] for r in rows if r["seed"] == 7}
    scopes = {"seven": [r for r in rows if r["cell"] in seven], "all": rows}
    labels = {"floor": lambda r: int(r["y_none"] > r["floor"]), "nats": lambda r: int(r["y_none"] > THRESHOLD)}
    return {"rows": rows} | {k: {s: loso(rs, lab) for s, rs in scopes.items()} for k, lab in labels.items()}


def _rule(rule) -> str:
    if rule["j"] is None:
        return "constant: " + ("malignant" if rule["side"] > 0 else "benign")
    return f"malignant if {FEATURES[rule['j']]} {'>' if rule['side'] > 0 else '<'} {rule['t']:.3g}"


def markdown(sc: dict) -> str:
    lines = ["### Triage from free stats (exploratory, leave-one-seed-out one-split stump)", ""]
    labels = (("floor", "Y(none) > 2 sigma_chaos"), ("nats", f"Y(none) > {THRESHOLD} nats"))
    scopes = (("seven", "7-seed cells"), ("all", "all cells"))
    for (key, what), (scope, where) in itertools.product(labels, scopes):
        v = sc[key][scope]
        lines.append(f"**Label {what}, {where}:** {v['n']} rows, {v['malignant']} malignant, seeds {v['seeds']}.")
        if not v["testable"]:
            lines += ["Not testable: one class or one seed.", ""]
            continue
        (tn, fp), (fn, tp) = v["confusion"]
        verdict = "beats" if v["beats_majority"] else "does not beat (negative result)"
        lines += [
            f"Leave-one-seed-out accuracy {v['acc']:.3f}; the majority rule scores {v['acc_majority']:.3f}, so the "
            f"stump {verdict} it. Rule on all rows: {_rule(v['rule'])} (training accuracy {v['rule']['acc']:.3f}); "
            f"features chosen across folds: {', '.join(v['fold_features'])}.",
            "",
            "| | predicted benign | predicted malignant |",
            "|---|---|---|",
            f"| benign | {tn} | {fp} |",
            f"| malignant | {fn} | {tp} |",
            "",
        ]
    lines += ["| Cell | c | seed | log(x_bar/x_c) | log(q50/x_c) | log(q90/x_c) | mem_left | Y(none) | 2 sigma |",
              "|---" * 9 + "|"]
    for r in sc["rows"]:
        x = " | ".join(f"{v:.3g}" for v in r["x"])
        lines.append(f"| {r['cell']} | {r['c']:g} | {r['seed']} | {x} | {r['y_none']:.4f} | {r['floor']:.2g} |")
    return "\n".join(lines) + "\n"


def main(argv):
    runs = pv.load(argv[0])
    if not runs:
        raise SystemExit(f"no result files under {argv[0]}")
    print(markdown(score(runs)), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
