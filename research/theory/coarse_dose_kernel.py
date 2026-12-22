"""R-F2's kernel (Prop 1) per dose bin, on the coarse dose stats the prereg-v3 logs hold. Exploratory, zero fitted
parameters, no p-values.

    python -m research.theory.coarse_dose_kernel results/mi300x_2026-12-19/prereg_v3

The frozen test (`fit_kernel.py`) evaluated the per-coordinate law once, at the |u|-weighted mean dose x_bar, which
the heavy tail pins at pi ~ 1. The re-spec in docs/theory_results.md ("Re-spec for a future run: binned dose")
aggregates the per-bin loss terms instead:
    pi_agg = 1 - sum_b w_b (A_none^2 - A_mv^2) / sum_b w_b (A_v^2 - A_mv^2)
    R_v,agg = sum_b w_b A_v^2 / sum_b w_b A_mv^2
with w_b = sum of |u_i| over the bin. It wants a logged histogram, which no run has. This script applies that rule,
unchanged, to a histogram reconstructed from what each dose arm does log: x_bar and the unweighted 10/50/90% quantiles
of x over the hit coordinates (`autopsy/probes.py`, `dose_meter`). Two reconstructions, so their gap is the
reconstruction's sensitivity:
  - pc: a density constant in log x between the logged quantiles (10/40/40/10% of coordinates), each tail as wide in
    log x as its neighbouring interval; 6 bins (the middle two intervals split at their geometric midpoints).
  - ln: a log-normal with median x_q50 and sigma from the 10-90 spread (the logged q50 need not sit at its log-midpoint;
    the asymmetry is ignored); 7 equal-probability bins, each at its mid-probability quantile.
Assumption, stated: per-bin |u| is not logged, so it is modelled as Adam's step at the spike on a coordinate of dose x,
|u| ~ sqrt((kappa + (1-b1)^2 x / (1-b2)) / (1 + x)): the healthy |m|/sqrt(v) = sqrt(kappa), kappa = (1-b1)/(1+b1)
(Prop 2), in quadrature with the planted part, over v's growth 1 + x. The x_bar this implies is printed beside the
logged one as a check (it is not fitted to it). `pi pc count` drops the model: every coordinate weighs the same.
CPU test: research/tests/test_coarse_dose.py.
"""

from __future__ import annotations

import itertools
import math
import statistics
import sys
from statistics import NormalDist

from research.analysis import prereg_v3 as pv
from research.theory.fit_kernel import BETA1_SET, BETA2_SET, CELLS, LA_TOL, ORDER_MIN

Z90 = NormalDist().inv_cdf(0.9)  # 1.2816: a normal's 90% point in SDs
LN_BINS = 7


def areas(x, b1, b2, horizon, lag=0):
    """(A_none, A_v, A_mv) of `coupling.predict`, which is frozen and returns only pi and R_v. Same formulas."""
    s = [(1 - b1) * b1**j / math.sqrt(1 + x * b2**j) for j in range(horizon + 1)]
    a_mv, a_none = math.fsum(s[: lag + 1]), math.fsum(s)
    return a_none, a_mv + b1 ** (lag + 1) - b1 ** (horizon + 1), a_mv


def bins_pc(q10, q50, q90):
    """[(x_b, share of coordinates)]: piecewise-constant density in log x through the three quantiles, 6 bins at their
    geometric centres."""
    edges = [q10 * q10 / q50, q10, math.sqrt(q10 * q50), q50, math.sqrt(q50 * q90), q90, q90 * q90 / q50]
    return [(math.sqrt(a * b), p) for a, b, p in zip(edges, edges[1:], (0.1, 0.2, 0.2, 0.2, 0.2, 0.1))]


def bins_ln(q10, q50, q90, n=LN_BINS):
    """[(x_b, 1/n)]: log-normal through q50 and the 10-90 spread, n equal-probability bins."""
    mu, sig = math.log(q50), (math.log(q90) - math.log(q10)) / (2 * Z90)
    return [(math.exp(mu + sig * NormalDist().inv_cdf((k + 0.5) / n)), 1 / n) for k in range(n)]


def u_weight(x, b1, b2):
    """The modelled |u| of a coordinate at dose x (shape only; see the module docstring)."""
    return math.sqrt(((1 - b1) / (1 + b1) + (1 - b1) ** 2 * x / (1 - b2)) / (1 + x))


def binned(bins, b1, b2, horizon, weight=True) -> dict:
    """The re-spec's pi_agg and R_v,agg over `bins`, the plain weighted mean of per-bin pi (reported, not scored) and
    the x_bar the bins and weights imply."""
    num = den = rv_num = rv_den = pi_sum = x_sum = w_sum = 0.0
    for x, p in bins:
        w = p * (u_weight(x, b1, b2) if weight else 1.0)
        a_none, a_v, a_mv = areas(x, b1, b2, horizon)
        num, den = num + w * (a_none**2 - a_mv**2), den + w * (a_v**2 - a_mv**2)
        rv_num, rv_den = rv_num + w * a_v**2, rv_den + w * a_mv**2
        pi_sum += w * (1 - (a_none**2 - a_mv**2) / (a_v**2 - a_mv**2))
        x_sum, w_sum = x_sum + w * x, w_sum + w
    return {"pi": 1 - num / den, "R_v": rv_num / rv_den, "pi_mean": pi_sum / w_sum, "xbar": x_sum / w_sum}


def doses(res, arm):
    """(x_bar, (q10, q50, q90)) of one dose arm, or None if any is missing or a quantile is not positive."""
    xbar, q = pv._metric(res, arm, "xbar"), [pv._metric(res, arm, f"x_q{p}") for p in (10, 50, 90)]
    if xbar is None or None in q or min(q) <= 0:
        return None
    return xbar, tuple(q)


def seeds(runs, name):
    """(seed, result) for every seed `fit_kernel.cell` uses: the replay check passes and the E1 exclusion does not."""
    for k in range(1, 8):
        res = runs.get(name.format(k))
        if res is None or pv._replay_fails(res):
            continue
        if pv.exclusion({s: runs.get(f"s{k}_inj{s}") for s in pv.STEPS}):
            continue
        yield k, res


def seed_row(res, c, b1, b2, horizon) -> dict | None:
    got = doses(res, f"Px{c:g}")
    if got is None:
        return None
    xbar, q = got
    y = pv.planted(res, c)
    dec = pv.decompose(y)
    row = {"x": xbar, "q": q, "pi_meas": dec["pi"] if isinstance(dec["pi"], float) else None}
    row["pc"], row["ln"] = (binned(b(*q), b1, b2, horizon) for b in (bins_pc, bins_ln))
    row["pc_count"] = binned(bins_pc(*q), b1, b2, horizon, weight=False)["pi"]
    sigma, d, yv, r = pv.floor(res)["sigma"], dec["D"], y["v"], row["pc"]["R_v"]
    row["Rv_fail"] = None  # the frozen R_v check (fit_kernel.seed_row), with R_v,agg in place of R_v at x_bar
    if sigma and isinstance(d, float) and isinstance(yv, float):
        row["Rv_fail"] = not r / 2 <= yv / d <= 2 * r if d > 2 * sigma else yv / (2 * sigma) > 2 * r
    return row


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def score(runs: dict) -> dict:
    cells = {}
    for label, (name, b1, b2, horizon, cs) in CELLS.items():
        for eq, c in zip((10, 30), cs):
            rows = {k: r for k, res in seeds(runs, name) if (r := seed_row(res, c, b1, b2, horizon))}
            used = [r for r in rows.values() if r["pi_meas"] is not None]
            out = {"seeds": rows, "n": len(used), "L_a": "not testable"}
            for tag in ("pc", "ln"):
                out[f"pi_{tag}"] = _mean([r[tag]["pi"] for r in used])
                out[f"gap_{tag}"] = _mean([abs(r["pi_meas"] - r[tag]["pi"]) for r in used])
            out["pi_meas"] = _mean([r["pi_meas"] for r in used])
            out["pi_pc_count"] = _mean([r["pc_count"] for r in used])
            out["xbar_ratio"] = statistics.median([r["pc"]["xbar"] / r["x"] for r in rows.values()]) if rows else None
            if len(used) >= 2:  # L-a and L-c as frozen, on pi_agg (pc)
                if out["gap_pc"] <= LA_TOL:
                    out["L_a"] = "pass"
                elif out["pi_meas"] - out["pi_pc"] > LA_TOL:
                    out["L_a"] = "miss: contradicts"
                else:
                    out["L_a"] = "miss: known bias direction" if out["pi_meas"] < out["pi_pc"] else "miss"
            cells[label, eq] = out
    order = []  # L-b as frozen (fit_kernel.score), on pi_agg (pc)
    for group, eq in itertools.product((BETA1_SET, BETA2_SET), (10, 30)):
        for a, b in itertools.combinations(group, 2):
            x, y = cells[a, eq], cells[b, eq]
            if x["L_a"] == "not testable" or y["L_a"] == "not testable" or abs(x["pi_pc"] - y["pi_pc"]) < ORDER_MIN:
                continue
            same = (x["pi_pc"] - y["pi_pc"]) * (x["pi_meas"] - y["pi_meas"]) > 0
            order.append({"a": a, "b": b, "c": eq, "same_order": same})
    testable = [v for v in cells.values() if v["L_a"] != "not testable"]
    return {"cells": cells, "order": order, "L_a_passed": sum(v["L_a"] == "pass" for v in testable),
            "L_a_testable": len(testable)}


def markdown(sc: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    g = lambda v: "-" if v is None else f"{v:.3g}"  # noqa: E731
    rows = [r for v in sc["cells"].values() for r in v["seeds"].values()]
    rv = [r["Rv_fail"] for r in rows if r["Rv_fail"] is not None]
    lines = [
        "### Coarse-dose kernel on prereg-v3 (exploratory, reconstructed bins, zero fitted parameters)",
        "",
        f"On pi_agg from the piecewise-constant bins: L-a {sc['L_a_passed']} of {sc['L_a_testable']} testable cells; "
        f"L-b {sum(o['same_order'] for o in sc['order'])} of {len(sc['order'])} pairs with a predicted gap of "
        f"{ORDER_MIN} or more fall in the measured order; R_v check fails in {sum(rv)} of {len(rv)} seed-cells.",
        "",
        "| Cell | c (as at beta2 = 0.95) | seeds | pi measured | pi_agg pc | pi_agg ln | pi pc count | mean gap pc "
        "| mean gap ln | L-a (pc) | implied x_bar / logged (pc, median) |",
        "|---" * 11 + "|",
    ]
    for (label, eq), v in sc["cells"].items():
        lines.append(
            f"| {label} | {eq} | {v['n']} | {f(v['pi_meas'])} | {f(v['pi_pc'])} | {f(v['pi_ln'])} | "
            f"{f(v['pi_pc_count'])} | {f(v['gap_pc'])} | {f(v['gap_ln'])} | {v['L_a']} | "
            f"{g(v['xbar_ratio'])} |"
        )
    head = (
        "| Cell | c | seed | x_bar | x q10 | x q50 | x q90 | pi measured | pi_agg pc | residual pc | pi_agg ln "
        "| residual ln |"
    )
    lines += ["", head, "|---" * 12 + "|"]
    for (label, eq), v in sc["cells"].items():
        for k, r in v["seeds"].items():
            m = r["pi_meas"]
            res = {t: None if m is None else m - r[t]["pi"] for t in ("pc", "ln")}
            q = " | ".join(f"{x:.3g}" for x in r["q"])
            lines.append(
                f"| {label} | {eq} | {k} | {r['x']:.4g} | {q} | {f(m)} | {f(r['pc']['pi'])} | {f(res['pc'])} | "
                f"{f(r['ln']['pi'])} | {f(res['ln'])} |"
            )
    return "\n".join(lines) + "\n"


def main(argv):
    runs = pv.load(argv[0])
    if not runs:
        raise SystemExit(f"no result files under {argv[0]}")
    print(markdown(score(runs)), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
