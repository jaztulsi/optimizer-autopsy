"""Score R-F2's kernel (Prop 1) on the logged prereg-v3 dose arms, by the rule frozen in research/theory/README.md.

    python -m research.theory.fit_kernel results/mi300x_2026-12-19/prereg_v3

Nothing is fitted: beta1, beta2 and the steps left come from the design, the dose x_bar from each seed's log. Reads
result JSON only (no GPU). Exploratory, no p-values. CPU test: research/tests/test_fit_kernel.py.
"""

from __future__ import annotations

import itertools
import statistics
import sys

from research.analysis import prereg_v3 as pv
from research.theory.coupling import predict

# 16 cells: (instance name, beta1, beta2, steps left after the spike, its two planted doses standing for c = 10, 30)
CELLS = {
    "E1 1000": ("s{}_inj1000", 0.9, 0.95, 999, (10, 30)),
    "E1 1800": ("s{}_inj1800", 0.9, 0.95, 199, (10, 30)),
    "b1 0.8": ("s{}_b1_0.8", 0.8, 0.95, 199, (10, 30)),
    "b1 0.95": ("s{}_b1_0.95", 0.95, 0.95, 199, (10, 30)),
    "E2 0.95": ("s{}_b2_0.95_inj1980", 0.9, 0.95, 19, (10, 30)),
    "E2 0.99": ("s{}_b2_0.99_inj1900", 0.9, 0.99, 99, (22.4, 67.1)),
    "E2 0.999": ("s{}_b2_0.999_inj1000", 0.9, 0.999, 999, (70.7, 212)),
    "E2 0.99 ten": ("s{}_b2_0.99_inj1000", 0.9, 0.99, 999, (22.4, 67.1)),
}
BETA1_SET = ("b1 0.8", "E1 1800", "b1 0.95")
BETA2_SET = ("E2 0.95", "E2 0.99", "E2 0.999", "E2 0.99 ten")
LA_TOL = 0.15  # L-a: mean |pi_meas - pi_pred|
ORDER_MIN = 0.05  # L-b: predicted gaps below this have no order


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def seed_row(res, c, b1, b2, horizon) -> dict | None:
    """One seed of one cell, or None if the dose x_bar was not logged."""
    x = pv._metric(res, f"Px{c:g}", "xbar")
    if x is None:
        return None
    y = pv.planted(res, c)
    q = pv.decompose(y)
    pred = predict(x, b1, b2, horizon)
    row = {"x": x, "pi_pred": pred["pi"], "R_pred": pred["R_v"]}
    row["pi_meas"] = q["pi"] if isinstance(q["pi"], float) else None
    for p in (10, 90):  # spread only; the score uses x_bar
        xq = pv._metric(res, f"Px{c:g}", f"x_q{p}")
        row[f"pi_q{p}"] = None if xq is None else predict(xq, b1, b2, horizon)["pi"]
    sigma, d, yv = pv.floor(res)["sigma"], q["D"], y["v"]
    row["Rv_fail"] = None
    if sigma and isinstance(d, float) and isinstance(yv, float):
        if d > 2 * sigma:
            row["Rv_fail"] = not pred["R_v"] / 2 <= yv / d <= 2 * pred["R_v"]
        else:
            row["Rv_fail"] = yv / (2 * sigma) > 2 * pred["R_v"]
    return row


def cell(runs, name, c, b1, b2, horizon) -> dict:
    seeds = {}
    for k in range(1, 8):
        res = runs.get(name.format(k))
        if res is None or pv._replay_fails(res):
            continue
        e1 = {s: runs.get(f"s{k}_inj{s}") for s in pv.STEPS}
        if pv.exclusion(e1):
            continue
        row = seed_row(res, c, b1, b2, horizon)
        if row:
            seeds[k] = row
    used = [r for r in seeds.values() if r["pi_meas"] is not None]
    out = {"seeds": seeds, "n": len(used), "pi_meas": None, "pi_pred": None, "gap": None, "median_gap": None}
    out["L_a"] = "not testable"
    if len(used) >= 2:
        gaps = [abs(r["pi_meas"] - r["pi_pred"]) for r in used]
        out["pi_meas"] = _mean([r["pi_meas"] for r in used])
        out["pi_pred"] = _mean([r["pi_pred"] for r in used])
        out["gap"] = _mean(gaps)
        out["median_gap"] = statistics.median(gaps)  # not scored; a mean far above it means a few seeds drive the gap
        if out["gap"] <= LA_TOL:
            out["L_a"] = "pass"
        elif out["pi_meas"] - out["pi_pred"] > LA_TOL:  # L-c: keeping v inflated can only push pi_meas down
            out["L_a"] = "miss: contradicts"
        else:
            out["L_a"] = "miss: known bias direction" if out["pi_meas"] < out["pi_pred"] else "miss"
    return out


def score(runs: dict) -> dict:
    cells = {}
    for label, (name, b1, b2, horizon, doses) in CELLS.items():
        for eq, c in zip((10, 30), doses):
            cells[label, eq] = cell(runs, name, c, b1, b2, horizon)
    order, skipped = [], 0  # skipped: pairs with a side that has no prediction
    for group, eq in itertools.product((BETA1_SET, BETA2_SET), (10, 30)):
        for a, b in itertools.combinations(group, 2):
            x, y = cells[a, eq], cells[b, eq]
            if x["pi_pred"] is None or y["pi_pred"] is None:
                skipped += 1
                continue
            if abs(x["pi_pred"] - y["pi_pred"]) < ORDER_MIN:
                continue
            same = (x["pi_pred"] - y["pi_pred"]) * (x["pi_meas"] - y["pi_meas"]) > 0
            order.append({"a": a, "b": b, "c": eq, "same_order": same})
    testable = [v for v in cells.values() if v["L_a"] != "not testable"]
    passed = sum(v["L_a"] == "pass" for v in testable)
    out = {"cells": cells, "order": order, "order_skipped": skipped}
    return out | {"L_a_passed": passed, "L_a_testable": len(testable)}


def markdown(sc: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [
        "# R-F2 scored on prereg-v3 (exploratory, zero fitted parameters)",
        "",
        f"L-a: {sc['L_a_passed']} of {sc['L_a_testable']} testable cells pass "
        f"(the law holds only if all do). L-b: {sum(o['same_order'] for o in sc['order'])} of {len(sc['order'])} "
        f"pairs with a predicted order fall in it; {sc['order_skipped']} pairs skipped for lack of a prediction.",
        "",
        "| Cell | c (as at beta2 = 0.95) | seeds | pi measured | pi predicted | mean gap | median gap | L-a "
        "| R_v fails |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (label, eq), v in sc["cells"].items():
        rv = [r["Rv_fail"] for r in v["seeds"].values() if r["Rv_fail"] is not None]
        lines.append(
            f"| {label} | {eq} | {v['n']} | {f(v['pi_meas'])} | {f(v['pi_pred'])} | {f(v['gap'])} | "
            f"{f(v['median_gap'])} | {v['L_a']} | {sum(rv)} of {len(rv)} |"
        )
    head = "| Cell | c | seed | x_bar | pi measured | pi at x_bar | residual (meas - pred) | at x q10 | at x q90 |"
    lines += ["", head, "|---" * 9 + "|"]
    for (label, eq), v in sc["cells"].items():
        for k, r in v["seeds"].items():
            res = None if r["pi_meas"] is None else r["pi_meas"] - r["pi_pred"]
            lines.append(
                f"| {label} | {eq} | {k} | {r['x']:.4g} | {f(r['pi_meas'])} | {f(r['pi_pred'])} | {f(res)} | "
                f"{f(r['pi_q10'])} | {f(r['pi_q90'])} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    runs = pv.load(sys.argv[1])
    if not runs:
        raise SystemExit(f"no result files under {sys.argv[1]}")
    print(markdown(score(runs)), end="")
