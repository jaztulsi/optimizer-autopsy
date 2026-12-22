"""Can anything in the prereg-v3 logs fix Prop 1's aggregate prediction? Exploratory, no p-values, no GPU.

    python -m research.theory.kernel_fix results/mi300x_2026-12-19/prereg_v3

The base rule is coarse_dose_kernel's (PR #77): pc bins, modelled |u| weights, lag 0. Each check changes one thing
(docs/theory/kernel_fix_hypotheses.md):
  eps     Adam's eps in the damper. With rho = eps / sqrt(v_hat), j steps after the spike the spike's share of the
          update is (1 - b1) b1^j z / (sqrt(1 + x b2^j) + rho), and 1 + rho once v is undone. rho is not logged, so
          only its direction is read, at rho = 0.3, 1, 3.
  bias    raw v is still filling at the fork while v_hat is flat: x b2^j becomes x b2^j (1 - b2^t) / (1 - b2^(t+j)),
          t = the spike's step. m_hat's factor 1 / (1 - b1^(t+j)) is within 1e-39 of 1 here (t >= 1000): left out.
  weight  under coupling.py's own quadratic-loss assumption a coordinate's loss weight is h_i d_i^2, d_i = eta z_i A
          and z_i^2 = x_i / (1 - b2): so h_i x_i, not |u_i|. h is not logged. The family w = x^alpha covers it:
          alpha = 0 counts coordinates, alpha = 1 is flat curvature. pi_agg rises with alpha (the weight moves to large
          x, where pi(x) is larger), so alpha* with pi_agg = pi_meas is found by bisection, per seed-cell. Leave one
          cell out: each cell is predicted with the median alpha* of the other 15 cells (one fitted number).
  bins    n equal-probability bins, n = 3, 5, 7, 10, 20, from the pc and ln quantile functions of the three logged
          quantiles (both as in coarse_dose_kernel).
  coupling  the only cross-coordinate number logged is cos(g, m) at the spike step (`repair/triage.py`); its Pearson
          correlation with the base residual across seed-cells is printed. A screen, not a test.
CPU test: research/tests/test_kernel_fix.py.
"""

from __future__ import annotations

import math
import statistics
import sys
from statistics import NormalDist

from research.analysis import prereg_v3 as pv
from research.theory import coarse_dose_kernel as cdk
from research.theory.fit_kernel import CELLS, LA_TOL

NS = (3, 5, 7, 10, 20)
RHOS = (0.3, 1.0, 3.0)
STEPS = 1999  # the last step of every prereg-v3 run; the spike sits at STEPS - horizon


def areas(x, b1, b2, horizon, rho=0.0, t=None):
    """(A_none, A_v, A_mv) at lag 0, as coarse_dose_kernel.areas, plus eps (rho) and v's fill at step t."""
    jmax = min(horizon, int(40 / -math.log(b1)))  # ponytail: b1^j < 5e-18 past jmax, below fsum's rounding

    def q(j):
        r = 1.0 if t is None else (1 - b2**t) / (1 - b2 ** (t + j))
        return (1 + rho) / (math.sqrt(1 + x * b2**j * r) + rho)

    s = [(1 - b1) * b1**j * q(j) for j in range(jmax + 1)]
    return math.fsum(s), s[0] + b1 - b1 ** (horizon + 1), s[0]


def qf_pc(q10, q50, q90):
    """Quantile function of the pc reconstruction: linear in log x between the logged quantiles, tails as wide in
    log x as their neighbouring interval."""
    a, b, c = math.log(q10), math.log(q50), math.log(q90)
    lx = [2 * a - b, a, b, c, 2 * c - b]
    ps = (0.0, 0.1, 0.5, 0.9, 1.0)

    def f(p):
        k = next(i for i in range(4) if p <= ps[i + 1])
        return math.exp(lx[k] + (lx[k + 1] - lx[k]) * (p - ps[k]) / (ps[k + 1] - ps[k]))

    return f


def qf_ln(q10, q50, q90):
    mu, sig = math.log(q50), (math.log(q90) - math.log(q10)) / (2 * cdk.Z90)
    return lambda p: math.exp(mu + sig * NormalDist().inv_cdf(p))


def bins(qf, n):
    return [(qf((k + 0.5) / n), 1 / n) for k in range(n)]


def terms(bs, b1, b2, horizon, **kw):
    """[(x, p, N, D)] per bin: N = A_none^2 - A_mv^2, D = A_v^2 - A_mv^2, so pi(x) = 1 - N / D."""
    out = []
    for x, p in bs:
        a_n, a_v, a_mv = areas(x, b1, b2, horizon, **kw)
        out.append((x, p, a_n * a_n - a_mv * a_mv, a_v * a_v - a_mv * a_mv))
    return out


def pi_agg(tm, weight):
    """The re-spec's ratio of sums, 1 - sum w N / sum w D, with w = p * weight(x)."""
    num = math.fsum(p * weight(x) * n for x, p, n, _ in tm)
    return 1 - num / math.fsum(p * weight(x) * d for x, p, _, d in tm)


def alpha_star(tm, target, lo=-1.0, hi=3.0):
    """alpha with pi_agg(w = x^alpha) = target, or None if target is outside what [lo, hi] reaches."""
    f = lambda a: pi_agg(tm, lambda x: x**a) - target  # noqa: E731
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def cos_gm(res, c):
    tri = ((res.get("branches") or {}).get(f"Px{c:g}") or {}).get("metrics", {}).get("triage") or {}
    return tri[min(tri, key=int)].get("cos_gm") if tri else None


def seed_row(res, c, b1, b2, h) -> dict | None:
    got = cdk.doses(res, f"Px{c:g}")
    pim = pv.decompose(pv.planted(res, c))["pi"]
    if got is None or not isinstance(pim, float):
        return None
    q = got[1]
    u = lambda x: cdk.u_weight(x, b1, b2)  # noqa: E731
    one, lin = (lambda x: 1.0), (lambda x: x)
    pc, ln = terms(cdk.bins_pc(*q), b1, b2, h), terms(cdk.bins_ln(*q), b1, b2, h)
    row = {"q": q, "meas": pim, "base": pi_agg(pc, u), "cos_gm": cos_gm(res, c)}
    row["eps"] = {r: pi_agg(terms(cdk.bins_pc(*q), b1, b2, h, rho=r), u) for r in RHOS}
    row["bias"] = pi_agg(terms(cdk.bins_pc(*q), b1, b2, h, t=STEPS - h), u)
    row["w"] = {f"{tag} {wn}": pi_agg(tm, wf) for tag, tm in (("pc", pc), ("ln", ln))
                for wn, wf in (("count", one), ("u", u), ("x", lin))}
    row["alpha"] = {"pc": alpha_star(pc, pim), "ln": alpha_star(ln, pim)}
    row["tm"] = pc
    row["bins"] = {}
    for tag, qf in (("pc", qf_pc(*q)), ("ln", qf_ln(*q))):
        for n in NS:
            tm = terms(bins(qf, n), b1, b2, h)
            row["bins"][tag, n] = {"u": pi_agg(tm, u), "count": pi_agg(tm, one)}
    return row


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def score(runs: dict) -> dict:
    cells = {}
    for label, (name, b1, b2, h, cs) in CELLS.items():
        for eq, c in zip((10, 30), cs):
            rows = [r for _, res in cdk.seeds(runs, name) if (r := seed_row(res, c, b1, b2, h))]
            if rows:
                cells[label, eq] = {"rows": rows, "alpha": _med(r["alpha"]["pc"] for r in rows)}
    for key, cell in cells.items():  # leave one cell out: alpha from the other cells' medians
        a = _med(v["alpha"] for k, v in cells.items() if k != key)
        cell["alpha_loco"] = a
        meas = [r["meas"] for r in cell["rows"]]
        pred = [pi_agg(r["tm"], lambda x: x**a) for r in cell["rows"]] if a is not None else None
        cell["loco"] = None if pred is None else statistics.fmean(pred)
        cell["loco_gap"] = None if pred is None else statistics.fmean(abs(m - p) for m, p in zip(meas, pred))
        sd = statistics.stdev(meas) if len(meas) > 1 else None
        cell["sd"] = sd
        cell["loco_noise"] = (
            None if pred is None or sd is None
            else abs(statistics.fmean(meas) - cell["loco"]) <= 2 * sd / math.sqrt(len(meas))
        )
    return cells


def markdown(cells: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    rows = [r for c in cells.values() for r in c["rows"]]
    n = len(rows)
    under = lambda key: sum(key(r) < r["meas"] for r in rows)  # noqa: E731
    out = [f"### Kernel-fix checks on prereg-v3 ({n} seed-cells; base = PR #77's pc bins with modelled |u|)", ""]
    out.append(f"Base under-predicts in {under(lambda r: r['base'])} of {n}.")
    for rho in RHOS:
        lower = sum(r["eps"][rho] <= r["base"] + 1e-12 for r in rows)
        out.append(f"- eps, rho = {rho:g}: under-predicts in {under(lambda r: r['eps'][rho])} of {n}; "
                   f"pi_agg at or below base in {lower} of {n}; mean shift "
                   f"{statistics.fmean(r['eps'][rho] - r['base'] for r in rows):+.3f}.")
    shift = [r["bias"] - r["base"] for r in rows]
    out.append(f"- bias correction: under-predicts in {under(lambda r: r['bias'])} of {n}; shift from base "
               f"{min(shift):+.4f} to {max(shift):+.4f}.")
    for k in rows[0]["w"]:
        out.append(f"- weight {k}: under-predicts in {under(lambda r: r['w'][k])} of {n}; mean residual (meas - pred) "
                   f"{statistics.fmean(r['meas'] - r['w'][k] for r in rows):+.3f}.")
    br = sum(r["w"]["pc count"] <= r["meas"] <= r["w"]["pc x"] for r in rows)
    out.append(f"- bracket: pi_agg(count) <= pi_meas <= pi_agg(x) in {br} of {n} (pc).")
    for tag in ("pc", "ln"):
        a = [r["alpha"][tag] for r in rows if r["alpha"][tag] is not None]
        if a:
            qs = statistics.quantiles(a, n=10) if len(a) > 1 else [a[0]] * 9
            out.append(f"- alpha* ({tag}): found in {len(a)} of {n}; median {statistics.median(a):.3f}, "
                       f"10-90% {qs[0]:.3f} to {qs[-1]:.3f}, min {min(a):.3f}, max {max(a):.3f}.")
    pairs = [(r["meas"] - r["base"], r["cos_gm"]) for r in rows if r["cos_gm"] is not None]
    if len(pairs) > 2:
        cor = statistics.correlation(*zip(*pairs))
        out.append(f"- coupling screen: Pearson r(base residual, cos(g, m)) = {cor:+.3f} over {len(pairs)} seed-cells; "
                   f"cos(g, m) from {min(p[1] for p in pairs):+.3f} to {max(p[1] for p in pairs):+.3f}.")
    la = sum(c["loco_gap"] is not None and c["loco_gap"] <= LA_TOL for c in cells.values())
    nz = sum(bool(c["loco_noise"]) for c in cells.values())
    out.append(f"- leave one cell out, w = x^alpha: L-a (mean gap <= {LA_TOL}) in {la} of {len(cells)} cells; "
               f"cell mean within 2 SE of the measured mean in {nz} of {len(cells)}.")
    out += ["", "| Cell | c | seeds | pi meas (SD) | base | rho=1 | bias | pc count | pc x | alpha* (median) "
            "| alpha LOCO | pi LOCO | gap LOCO |", "|---" * 13 + "|"]
    for (label, eq), c in cells.items():
        rs = c["rows"]
        m = lambda key: statistics.fmean(key(r) for r in rs)  # noqa: E731
        out.append(
            f"| {label} | {eq} | {len(rs)} | {m(lambda r: r['meas']):.3f} ({f(c['sd'])}) "
            f"| {m(lambda r: r['base']):.3f} "
            f"| {m(lambda r: r['eps'][1.0]):.3f} | {m(lambda r: r['bias']):.3f} "
            f"| {m(lambda r: r['w']['pc count']):.3f} "
            f"| {m(lambda r: r['w']['pc x']):.3f} | {f(c['alpha'])} | {f(c['alpha_loco'])} | {f(c['loco'])} "
            f"| {f(c['loco_gap'])} |"
        )
    out += ["", "| bins | recon | mean pi (|u|) | under (|u|) | mean pi (count) | under (count) |", "|---" * 6 + "|"]
    for tag in ("pc", "ln"):
        for k in NS:
            vals = [r["bins"][tag, k] for r in rows]
            out.append(
                f"| {k} | {tag} | {statistics.fmean(v['u'] for v in vals):.3f} "
                f"| {sum(v['u'] < r['meas'] for v, r in zip(vals, rows))} of {n} "
                f"| {statistics.fmean(v['count'] for v in vals):.3f} "
                f"| {sum(v['count'] < r['meas'] for v, r in zip(vals, rows))} of {n} |"
            )
    out.append(f"\nMeasured pi, mean over the {n} seed-cells: {statistics.fmean(r['meas'] for r in rows):.3f}.")
    return "\n".join(out) + "\n"


def main(argv):
    runs = pv.load(argv[0])
    if not runs:
        raise SystemExit(f"no result files under {argv[0]}")
    print(markdown(score(runs)), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
