"""The spread of Prop 1's pi(x_i) across hit coordinates, per prereg-v3 dose arm. Exploratory, zero fitted parameters.

    python -m research.theory.distribution_kernel results/mi300x_2026-12-19/prereg_v3

pi(x) is increasing in x at every cell's betas and horizon (checked on a grid in research/tests/test_coarse_dose.py),
so the 10/50/90% quantiles of pi(x_i) over coordinates are pi at the logged 10/50/90% quantiles of x: exact, with no
reconstruction. The 25/75% (the IQR) need one; both of `coarse_dose_kernel`'s are given. These are quantiles over
coordinates counted alike, as the logged quantiles are.

What is measured is not a per-coordinate pi: each arm and seed gives one aggregate pi (prereg-v3 Quantities). So the
check is whether that aggregate lies inside the predicted per-coordinate interval, seed by seed, and the table sets the
across-seed 10/50/90% of the measured pi beside the predicted ones (medians over seeds). The two are different
distributions; inside-the-IQR is a consistency check, not a test of the shape. CPU test: tests/test_coarse_dose.py.
"""

from __future__ import annotations

import math
import statistics
import sys
from statistics import NormalDist

from research.analysis import prereg_v3 as pv
from research.theory.coarse_dose_kernel import Z90, doses, seeds
from research.theory.coupling import predict
from research.theory.fit_kernel import CELLS

Z75 = NormalDist().inv_cdf(0.75)


def iqr_x(q10, q50, q90) -> dict:
    """{reconstruction: (x25, x75)}: pc is log-uniform with 40% of coordinates between q10 and q50 (and q50, q90)."""
    sig = (math.log(q90) - math.log(q10)) / (2 * Z90)
    return {
        "pc": (q10 * (q50 / q10) ** 0.375, q50 * (q90 / q50) ** 0.625),
        "ln": (q50 * math.exp(-Z75 * sig), q50 * math.exp(Z75 * sig)),
    }


def seed_row(res, c, b1, b2, horizon) -> dict | None:
    got = doses(res, f"Px{c:g}")
    if got is None:
        return None
    q = got[1]
    pi = lambda x: predict(x, b1, b2, horizon)["pi"]  # noqa: E731
    dec = pv.decompose(pv.planted(res, c))
    row = {"pred": [pi(x) for x in q], "pi_meas": dec["pi"] if isinstance(dec["pi"], float) else None}
    row["iqr"] = {t: (pi(lo), pi(hi)) for t, (lo, hi) in iqr_x(*q).items()}
    m = row["pi_meas"]
    for t, (lo, hi) in row["iqr"].items():
        row[f"in_{t}"] = None if m is None else lo <= m <= hi
    row["in_1090"] = None if m is None else row["pred"][0] <= m <= row["pred"][2]
    return row


def _q(xs):
    """Across-seed 10/50/90% (inclusive deciles); None below two values."""
    if len(xs) < 2:
        return None
    d = statistics.quantiles(xs, n=10, method="inclusive")
    return d[0], statistics.median(xs), d[8]


def score(runs: dict) -> dict:
    cells = {}
    for label, (name, b1, b2, horizon, cs) in CELLS.items():
        for eq, c in zip((10, 30), cs):
            rows = {k: r for k, res in seeds(runs, name) if (r := seed_row(res, c, b1, b2, horizon))}
            used = [r for r in rows.values() if r["pi_meas"] is not None]
            med = lambda f: statistics.median([f(r) for r in rows.values()]) if rows else None  # noqa: E731
            cells[label, eq] = {
                "seeds": rows,
                "n": len(used),
                "pred": [med(lambda r, i=i: r["pred"][i]) for i in range(3)],
                "iqr_pc": [med(lambda r, i=i: r["iqr"]["pc"][i]) for i in range(2)],
                "meas": _q([r["pi_meas"] for r in used]),
                **{f"in_{t}": sum(r[f"in_{t}"] for r in used) for t in ("pc", "ln", "1090")},
            }
    return {"cells": cells}


def markdown(sc: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    cells = sc["cells"].values()
    tot = {t: sum(v[f"in_{t}"] for v in cells) for t in ("pc", "ln", "1090")}
    n = sum(v["n"] for v in cells)
    lines = [
        "### Distribution of pi(x_i) across coordinates (exploratory, zero fitted parameters)",
        "",
        f"Measured aggregate pi inside its own predicted per-coordinate IQR: {tot['pc']} of {n} seed-cells (pc), "
        f"{tot['ln']} of {n} (ln); inside the 10-90% range: {tot['1090']} of {n}.",
        "",
        "| Cell | c (as at beta2 = 0.95) | seeds | pred q10 | pred q25 (pc) | pred q50 | pred q75 (pc) | pred q90 "
        "| meas q10 | meas q50 | meas q90 | in IQR pc | in IQR ln | in 10-90 |",
        "|---" * 14 + "|",
    ]
    for (label, eq), v in sc["cells"].items():
        p, iq, m = v["pred"], v["iqr_pc"], v["meas"] or (None,) * 3
        lines.append(
            f"| {label} | {eq} | {v['n']} | {f(p[0])} | {f(iq[0])} | {f(p[1])} | {f(iq[1])} | {f(p[2])} | "
            f"{f(m[0])} | {f(m[1])} | {f(m[2])} | {v['in_pc']} of {v['n']} | {v['in_ln']} of {v['n']} | "
            f"{v['in_1090']} of {v['n']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv):
    runs = pv.load(argv[0])
    if not runs:
        raise SystemExit(f"no result files under {argv[0]}")
    print(markdown(score(runs)), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
