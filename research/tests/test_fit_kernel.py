"""CPU checks for research/theory/fit_kernel.py on synthetic results, and for the closed forms in propositions.md."""

import math

import pytest

from research.theory import fit_kernel as fk
from research.theory.coupling import predict


def _res(c_pi):
    """A dose instance whose arms have exactly the given pi at each planted dose. c_pi: {dose: (x_bar, pi)}."""
    ys = {"B*": 0.0, "Pl_0": 0.0, "Pl_w#0": 1e-4, "Pl_w#1": -1e-4}
    metrics = {}
    for c, (x, pi) in c_pi.items():
        d, em, ev = 0.001, 0.1, 0.002
        arm = f"Px{c:g}"
        ys |= {arm: d + em + ev - pi * em, f"{arm}|U_mv@0": d, f"{arm}|U_v@0": d + em, f"{arm}|U_m@0": d + ev}
        metrics[arm] = {"xbar": x}
    br = {n: {"val": {"1999": 3.0 + y}, "metrics": metrics.get(n, {})} for n, y in ys.items()}
    return {"horizons": [1999], "branches": br}


def _runs(offset):
    """Two seeds of every cell, each measuring the law's own pi plus `offset`, at x_bar = 5."""
    runs = {}
    for name, b1, b2, horizon, doses in fk.CELLS.values():
        pi = predict(5.0, b1, b2, horizon)["pi"] + offset
        for k in (1, 2):
            runs[name.format(k)] = _res({c: (5.0, pi) for c in doses})
    return runs


def test_score_passes_on_the_law_and_fails_off_it():
    sc = fk.score(_runs(0.0))
    assert (sc["L_a_passed"], sc["L_a_testable"]) == (16, 16)
    assert sc["order"] and all(o["same_order"] for o in sc["order"])
    assert "16 of 16" in fk.markdown(sc)
    low, high = fk.score(_runs(-0.2)), fk.score(_runs(0.2))
    assert all(v["median_gap"] == pytest.approx(0.2, abs=1e-6) for v in high["cells"].values())
    assert "| -0.200 |" in fk.markdown(low)  # the per-seed residual column
    assert low["L_a_passed"] == high["L_a_passed"] == 0
    assert low["cells"]["E1 1000", 10]["L_a"] == "miss: known bias direction"
    assert high["cells"]["E1 1000", 10]["L_a"] == "miss: contradicts"


def test_one_seed_is_not_testable():
    sc = fk.score({k: v for k, v in _runs(0.0).items() if k.startswith("s1_")})
    assert sc["L_a_testable"] == 0 and sc["order"] == []
    assert sc["order_skipped"] == 18  # (3 beta1 pairs + 6 beta2 pairs) x 2 doses


@pytest.mark.parametrize(("b2", "k_star", "d"), [(0.95, 8.37, 5.84), (0.999, 25.0, 31.8)])
def test_blind_step_and_ceiling(b2, k_star, d):
    b1 = 0.9
    r = b1 / math.sqrt(b2)
    c = math.sqrt((1 - b2) / (1 - b1**2))
    k = math.log(c) / math.log(r)
    assert k == pytest.approx(k_star, abs=0.05)
    assert (1 - b1) / math.sqrt(1 - b2) / (1 - r) == pytest.approx(d, rel=0.005)
    # Prop 2 on the recursion itself: a huge spike's |m|/sqrt(v) sits at the noise level at k*.
    z, age = 1e6, round(k)
    size = (1 - b1) * b1**age * z / math.sqrt(1 + (1 - b2) * z**2 * b2**age)
    assert size == pytest.approx(math.sqrt((1 - b1) / (1 + b1)) * r ** (age - k), rel=1e-3)
    # Prop 3: the echo stays under min(z, D), rises with z and reaches D.
    psi = [sum((1 - b1) * b1**j * s / math.sqrt(1 + (1 - b2) * s**2 * b2**j) for j in range(2000)) for s in
           (0.5, d, 1e9)]
    assert psi[0] < psi[1] < psi[2] <= d * 1.005 and psi[0] <= 0.5
    assert psi[2] == pytest.approx(d, rel=0.01)


def test_shapley_shares_sum_to_the_total():
    # Prop 5.2 on a 2^3 table with non-zero pairwise interactions.
    y = {s: 3.0 + 0.1 * len(s) ** 2 + 0.01 * ("q" in s) * ("l" in s) for s in map(frozenset, _subsets("qml"))}
    weight = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}
    phi = [sum(weight[len(s)] * (y[s | {g}] - y[s]) for s in y if g not in s) for g in "qml"]
    assert sum(phi) == pytest.approx(y[frozenset("qml")] - y[frozenset()])


def _subsets(items):
    return [{c for i, c in enumerate(items) if n >> i & 1} for n in range(2 ** len(items))]
