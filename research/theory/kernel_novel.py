"""Three zero-parameter routes from what prereg-v3 logs (x_bar and the 10/50/90% quantiles of x) to Prop 1's aggregate
pi. No fitted number, no p-values, no GPU. docs/theory/kernel_novel_methods.md.

    python -m research.theory.kernel_novel results/mi300x_2026-12-19/prereg_v3

pi_agg = 1 - E[w N] / E[w D] over the dose law of the hit coordinates, with N, D of kernel_fix.terms and w the loss
weight: count (w = 1), coarse_dose_kernel's modelled |u|, or x (quadratic loss, flat curvature).
  bracket  over every dose law with the logged quantiles (10% of coordinates in [0, q10], 40% in [q10, q50], 40% in
           [q50, q90], 10% above q90), pi_agg's extremes are the roots t of inf E[w (N - t D)] = 0 (Dinkelbach), and the
           inf splits by interval: sum_k p_k min_{x in I_k} w (N - t D). With the mean pinned too (E x = x_bar, as
           specified; x_bar is logged |u|-weighted over a wider support, so this is an assumption) the inf is the
           Lagrange dual max_mu sum_k p_k min_{x in I_k} [w (N - t D) + mu x] - mu x_bar. Exact on a 0.02-decade grid
           from 1e-12 to 1e30 (1e30 stands for infinity).
  maxent   the largest-Shannon-entropy density on (0, inf) with the three quantiles and mean x_bar: exp(lam x) on every
           interval, one lam < 0 set by the mean. With the quantiles alone it does not exist (the tail is not
           normalisable).
  hull     pi_agg = sum_i omega_i pi(x_i) with omega_i = w_i D(x_i) >= 0, for any per-coordinate weight w_i (any
           diagonal curvature): the reachable set is the hull of the pi(x_i) present, which contains [pi(q10), pi(q90)]
           when pi(x) rises with x (checked on the grid per cell).
CPU test: research/tests/test_kernel_novel.py.
"""

from __future__ import annotations

import math
import statistics
import sys

import numpy as np

from research.analysis import prereg_v3 as pv
from research.theory import coarse_dose_kernel as cdk
from research.theory.fit_kernel import CELLS

P = (0.1, 0.4, 0.4, 0.1)  # coordinate share of each quantile interval
GRID = np.logspace(-12, 30, 2101)
XMAX = 1e30
WEIGHTS = ("count", "u", "x")


def nd(xs, b1, b2, h):
    """(N, D) on an array of doses, kernel_fix.terms vectorised: pi(x) = 1 - N / D."""
    j = np.arange(min(h, int(40 / -math.log(b1))) + 1)
    s = (1 - b1) * b1**j / np.sqrt(1 + np.multiply.outer(np.asarray(xs, float), b2**j))
    a_n, a_mv = s.sum(1), s[:, 0]
    a_v = a_mv + b1 - b1 ** (h + 1)
    return a_n**2 - a_mv**2, a_v**2 - a_mv**2


def weight(name, xs, b1, b2):
    xs = np.asarray(xs, float)
    if name == "count":
        return np.ones_like(xs)
    if name == "u":
        return np.sqrt(((1 - b1) / (1 + b1) + (1 - b1) ** 2 * xs / (1 - b2)) / (1 + xs))
    return xs


def parts(q):
    """The doses searched in each quantile interval: its two ends and the grid points inside."""
    cuts = (0.0, *q, XMAX)
    return [np.concatenate(([a, b], GRID[(GRID > a) & (GRID < b)])) for a, b in zip(cuts, cuts[1:])]


def inf_e(xs, f, mean=None):
    """inf of E[f(x)] over dose laws with the logged quantiles (and E x = mean, if given), or None if no law fits."""
    if mean is None:
        return sum(p * v.min() for p, v in zip(P, f))
    if mean <= sum(p * x[0] for p, x in zip(P, xs)) or mean >= sum(p * x[1] for p, x in zip(P, xs)):
        return None

    def phi(mu):  # dual value and supergradient
        ks = [int(np.argmin(v + mu * x)) for x, v in zip(xs, f)]
        val = sum(p * (v[k] + mu * x[k]) for p, x, v, k in zip(P, xs, f, ks)) - mu * mean
        return val, sum(p * x[k] for p, x, k in zip(P, xs, ks)) - mean

    lo, hi = -120.0, 120.0  # mu = 1e-40 sinh(s) spans 1e-40 .. 6e11 either sign
    for _ in range(90):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if phi(1e-40 * math.sinh(mid))[1] > 0 else (lo, mid)
    return max(phi(1e-40 * math.sinh(s))[0] for s in (lo, hi))


def bracket(xs, wn, wd, mean=None):
    """(pi_min, pi_max) of pi_agg over the dose laws inf_e ranges over, or None."""
    if inf_e(xs, wd, mean) is None:
        return None
    with np.errstate(invalid="ignore"):  # w = x is 0 at x = 0
        r = np.concatenate([n / d for n, d in zip(wn, wd)])
    lo0, hi0 = float(np.nanmin(r)) - 1e-9, float(np.nanmax(r)) + 1e-9
    lo, hi = lo0, hi0  # R_min: inf E[wN - t wD] falls through 0 at t = R_min
    for _ in range(45):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if inf_e(xs, [n - t * d for n, d in zip(wn, wd)], mean) > 0 else (lo, t)
    r_min = (lo + hi) / 2
    lo, hi = lo0, hi0  # R_max: inf E[t wD - wN] rises through 0 at t = R_max
    for _ in range(45):
        t = (lo + hi) / 2
        lo, hi = (lo, t) if inf_e(xs, [t * d - n for n, d in zip(wn, wd)], mean) >= 0 else (t, hi)
    return 1 - (lo + hi) / 2, 1 - r_min


def _g(t):  # E[(x - a) / L] of exp(lam x) on [a, a + L], t = lam L
    if t < -700:  # exp(-t) overflows; 1 / (1 - exp(-t)) is 0 to double precision
        return -1 / t
    return 0.5 + t / 12 if abs(t) < 1e-6 else 1 / -math.expm1(-t) - 1 / t


def maxent_lam(q, mean):
    """lam < 0 of the max-entropy density with the logged quantiles and E x = mean, or None if no lam fits."""
    cuts = (0.0, *q)

    def m(lam):
        body = sum(p * (a + (b - a) * _g(lam * (b - a))) for p, a, b in zip(P, cuts, cuts[1:]))
        return body + P[3] * (q[2] - 1 / lam)

    lo, hi = math.log(1e-40), math.log(1e10)  # log(-lam); m falls as -lam grows
    if not m(-math.exp(hi)) < mean < m(-math.exp(lo)):
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if m(-math.exp(mid)) > mean else (lo, mid)
    return -math.exp((lo + hi) / 2)


def maxent_points(q, lam, n=1000):
    """[(x, share)]: n equal-probability midpoints per interval of the max-entropy density."""
    cuts, u = (0.0, *q), (np.arange(n) + 0.5) / n
    out = []
    for p, a, b in zip(P, cuts, cuts[1:]):
        t = lam * (b - a)
        x = a + u * (b - a) if abs(t) < 1e-12 else a + np.log1p(u * math.expm1(t)) / lam
        out.append((x, np.full(n, p / n)))
    out.append((q[2] + np.log1p(-u) / lam, np.full(n, P[3] / n)))
    return np.concatenate([x for x, _ in out]), np.concatenate([s for _, s in out])


def pi_points(xs, ps, w, b1, b2, h):
    n, d = nd(xs, b1, b2, h)
    ww = np.asarray(ps) * weight(w, xs, b1, b2)
    return 1 - float((ww * n).sum() / (ww * d).sum())


def pi_of(x, b1, b2, h):
    n, d = nd([x], b1, b2, h)
    return 1 - float(n[0] / d[0])


def monotone(b1, b2, h):
    n, d = nd(GRID, b1, b2, h)
    return bool(np.all(np.diff(1 - n / d) >= -1e-12))


def seed_row(res, c, b1, b2, h) -> dict | None:
    got = cdk.doses(res, f"Px{c:g}")
    pim = pv.decompose(pv.planted(res, c))["pi"]
    if got is None or not isinstance(pim, float):
        return None
    xbar, q = got
    xs = parts(q)
    row = {"q": q, "xbar": xbar, "meas": pim, "br": {}, "br_mean": {}, "me": {}, "pc": {}, "ln": {}}
    lam = maxent_lam(q, xbar)
    me = None if lam is None else maxent_points(q, lam)
    nds = [nd(x, b1, b2, h) for x in xs]
    for w in WEIGHTS:
        ws = [weight(w, x, b1, b2) for x in xs]
        wn, wd = [wt * n for wt, (n, _) in zip(ws, nds)], [wt * d for wt, (_, d) in zip(ws, nds)]
        row["br"][w], row["br_mean"][w] = bracket(xs, wn, wd), bracket(xs, wn, wd, xbar)
        row["me"][w] = None if me is None else pi_points(*me, w, b1, b2, h)
        for tag, bs in (("pc", cdk.bins_pc(*q)), ("ln", cdk.bins_ln(*q))):
            row[tag][w] = pi_points([x for x, _ in bs], [p for _, p in bs], w, b1, b2, h)
    row["hull"] = (pi_of(q[0], b1, b2, h), pi_of(q[2], b1, b2, h))
    return row


def score(runs: dict) -> dict:
    cells = {}
    for label, (name, b1, b2, h, cs) in CELLS.items():
        for eq, c in zip((10, 30), cs):
            rows = [r | {"seed": k} for k, res in cdk.seeds(runs, name) if (r := seed_row(res, c, b1, b2, h))]
            if rows:
                cells[label, eq] = {"rows": rows, "monotone": monotone(b1, b2, h)}
    return cells


def _inside(br, m):
    return br is not None and br[0] - 1e-9 <= m <= br[1] + 1e-9


def markdown(cells: dict) -> str:
    rows = [r for c in cells.values() for r in c["rows"]]
    n = len(rows)
    fm = statistics.fmean
    out = [f"### Zero-parameter aggregate methods on prereg-v3 ({n} seed-cells)", ""]
    out.append(f"pi(x) rises with x on the grid in {sum(c['monotone'] for c in cells.values())} of {len(cells)} "
               "cell configurations.")
    for w in WEIGHTS:
        for key, what in (("br", "quantiles"), ("br_mean", "quantiles + mean x_bar")):
            brs = [(r[key][w], r["meas"]) for r in rows if r[key][w] is not None]
            if not brs:
                out.append(f"- bracket, w = {w}, {what}: no feasible law in any seed-cell.")
                continue
            out.append(
                f"- bracket, w = {w}, {what}: feasible in {len(brs)} of {n}; contains pi measured in "
                f"{sum(_inside(b, m) for b, m in brs)}; mean [lo, hi] = [{fm(b[0] for b, _ in brs):.3f}, "
                f"{fm(b[1] for b, _ in brs):.3f}]; mean width {fm(b[1] - b[0] for b, _ in brs):.3f}; "
                f"measured below lo in {sum(m < b[0] - 1e-9 for b, m in brs)}, above hi in "
                f"{sum(m > b[1] + 1e-9 for b, m in brs)}."
            )
        pc_in = sum(_inside(r["br"][w], r["pc"][w]) for r in rows)
        out.append(f"  check: the pc point lies in its quantile bracket in {pc_in} of {n}.")
    for w in WEIGHTS:
        me = [(r["me"][w], r) for r in rows if r["me"][w] is not None]
        if not me:
            out.append(f"- maxent, w = {w}: no lam fits x_bar in any seed-cell.")
            continue
        out.append(
            f"- maxent, w = {w}: defined in {len(me)} of {n}; under-predicts in {sum(p < r['meas'] for p, r in me)}; "
            f"mean residual (meas - pred) {fm(r['meas'] - p for p, r in me):+.3f}; mean shift vs pc "
            f"{fm(p - r['pc'][w] for p, r in me):+.3f}, vs ln {fm(p - r['ln'][w] for p, r in me):+.3f}."
        )
    hin = sum(r["hull"][0] <= r["meas"] <= r["hull"][1] for r in rows)
    out.append(f"- hull: pi measured in [pi(q10), pi(q90)] in {hin} of {n}; mean [pi(q10), pi(q90)] = "
               f"[{fm(r['hull'][0] for r in rows):.3f}, {fm(r['hull'][1] for r in rows):.3f}].")
    f = lambda b: "-" if b is None else f"[{b[0]:.2f}, {b[1]:.2f}]"  # noqa: E731
    g = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    out += ["", "| Cell | c | seed | pi meas | br count | br count+mean | br u | br u+mean | br x | br x+mean "
            "| maxent count | maxent u | maxent x | pc u | hull |", "|---" * 15 + "|"]
    for (label, eq), c in cells.items():
        for r in c["rows"]:
            out.append(
                f"| {label} | {eq} | {r['seed']} | {r['meas']:.3f} | {f(r['br']['count'])} "
                f"| {f(r['br_mean']['count'])} | {f(r['br']['u'])} | {f(r['br_mean']['u'])} | {f(r['br']['x'])} "
                f"| {f(r['br_mean']['x'])} "
                f"| {g(r['me']['count'])} | {g(r['me']['u'])} | {g(r['me']['x'])} | {r['pc']['u']:.3f} "
                f"| {f(r['hull'])} |"
            )
    return "\n".join(out) + "\n"


def main(argv):
    runs = pv.load(argv[0])
    if not runs:
        raise SystemExit(f"no result files under {argv[0]}")
    print(markdown(score(runs)), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
