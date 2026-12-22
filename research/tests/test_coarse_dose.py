"""CPU checks for research/theory/{coarse_dose_kernel, distribution_kernel, triage_from_stats}.py on synthetic results,
then each script once on the committed prereg-v3 logs, printing its tables into the CI log."""

import math
from pathlib import Path

import pytest

from research.analysis import prereg_v3 as pv
from research.theory import coarse_dose_kernel as cdk
from research.theory import distribution_kernel as dk
from research.theory import triage_from_stats as tfs
from research.theory.coupling import predict
from research.theory.fit_kernel import CELLS

REAL = Path(__file__).resolve().parents[2] / "results" / "mi300x_2026-12-19" / "prereg_v3"


def _res(arms, sigma=1e-3):
    """A dose instance. arms: {dose: (q10, q50, q90, pi, y_none)}; x_bar = q90. Placebos give sigma_chaos = sigma."""
    ys = {"B*": 0.0, "Pl_0": 0.0} | {f"Pl_w#{i}": s * sigma for i, s in enumerate((1, -1))}
    metrics = {}
    for c, (q10, q50, q90, pi, y_none) in arms.items():
        em, ev = 0.1, 0.002
        d = y_none - em - ev + pi * em  # so that Y(none) = D + E_m + E_v + I with I = -pi E_m
        arm = f"Px{c:g}"
        ys |= {arm: y_none, f"{arm}|U_mv@0": d, f"{arm}|U_v@0": d + em, f"{arm}|U_m@0": d + ev}
        metrics[arm] = {"xbar": q90, "x_q10": q10, "x_q50": q50, "x_q90": q90}
    br = {n: {"val": {"1999": 3.0 + y}, "metrics": metrics.get(n, {})} for n, y in ys.items()}
    return {"horizons": [1999], "branches": br}


def test_areas_match_the_frozen_law():
    for x, (_, b1, b2, h, _) in zip((0.0, 0.3, 50.0, 1e6), CELLS.values()):
        a_none, a_v, a_mv = cdk.areas(x, b1, b2, h)
        p = predict(x, b1, b2, h)
        assert 1 - (a_none**2 - a_mv**2) / (a_v**2 - a_mv**2) == pytest.approx(p["pi"], abs=1e-12)
        assert (a_v / a_mv) ** 2 == pytest.approx(p["R_v"], rel=1e-12)


def test_reconstructions_honour_the_logged_quantiles():
    q10, q50, q90 = 1e-3, 2.0, 400.0
    pc = cdk.bins_pc(q10, q50, q90)
    assert sum(p for _, p in pc) == pytest.approx(1.0)
    assert sum(p for x, p in pc if x < q10) == pytest.approx(0.1)
    assert sum(p for x, p in pc if x < q50) == pytest.approx(0.5)
    assert sum(p for x, p in pc if x < q90) == pytest.approx(0.9)
    ln = cdk.bins_ln(q10, q50, q90)
    assert len(ln) == cdk.LN_BINS and ln[cdk.LN_BINS // 2][0] == pytest.approx(q50)
    lo, hi = dk.iqr_x(q10, q50, q90)["pc"]
    assert q10 < lo < q50 < hi < q90


def test_one_dose_gives_back_the_frozen_law():
    # every coordinate at the same x: the binned rule is the frozen rule at that x, whatever the weights
    for x in (0.01, 3.0, 1e5):
        for bins in (cdk.bins_pc(x, x, x), cdk.bins_ln(x, x, x)):
            for w in (True, False):
                assert cdk.binned(bins, 0.9, 0.95, 199, w)["pi"] == pytest.approx(predict(x, 0.9, 0.95, 199)["pi"])


def test_pi_increases_with_dose_in_every_cell():
    # distribution_kernel's quantiles rest on this
    grid = [10**k for k in range(-6, 10)]
    for _, b1, b2, h, _ in CELLS.values():
        pis = [predict(x, b1, b2, h)["pi"] for x in grid]
        assert all(a < b for a, b in zip(pis, pis[1:]))


def test_the_tail_no_longer_pins_pi_at_one():
    # seed 1, step 1000, Px10 as logged: x_bar ~ 7.2e5 puts the frozen law at ~1; the bulk sits near 3
    q = (1.12e-2, 2.87, 2.26e4)
    assert predict(7.2e5, 0.9, 0.95, 999)["pi"] > 0.99
    for b in (cdk.bins_pc, cdk.bins_ln):
        assert 0.05 < cdk.binned(b(*q), 0.9, 0.95, 999)["pi"] < 0.99


def _runs(pi_fn, y_fn):
    """Three seeds of every cell; pi_fn(b1, b2, h, q) -> measured pi, y_fn(c) -> Y(none)."""
    runs = {}
    q = (0.01, 3.0, 300.0)
    for name, b1, b2, h, cs in CELLS.values():
        for k in (1, 2, 3):
            runs[name.format(k)] = _res({c: (*q, pi_fn(b1, b2, h, q), y_fn(c)) for c in (1, *cs)})
    return runs


def test_coarse_score_passes_on_its_own_prediction_and_misses_off_it():
    on = lambda b1, b2, h, q: cdk.binned(cdk.bins_pc(*q), b1, b2, h)["pi"]  # noqa: E731
    sc = cdk.score(_runs(on, lambda c: 0.2))
    assert (sc["L_a_passed"], sc["L_a_testable"]) == (16, 16)
    assert all(v["gap_pc"] == pytest.approx(0.0, abs=1e-9) for v in sc["cells"].values())
    assert "16 of 16" in cdk.markdown(sc)
    off = cdk.score(_runs(lambda *a: on(*a) - 0.3, lambda c: 0.2))
    assert off["L_a_passed"] == 0 and off["cells"]["E1 1000", 10]["L_a"] == "miss: known bias direction"


def test_distribution_score_counts_inside_the_iqr():
    mid = lambda b1, b2, h, q: predict(q[1], b1, b2, h)["pi"]  # noqa: E731
    sc = dk.score(_runs(mid, lambda c: 0.2))  # measured pi = the predicted median: inside
    assert all(v["in_pc"] == v["in_ln"] == v["in_1090"] == v["n"] == 3 for v in sc["cells"].values())
    out = dk.score(_runs(lambda *a: 1.5, lambda c: 0.2))  # above any pi: outside
    assert all(v["in_1090"] == 0 for v in out["cells"].values())
    assert "of 48 seed-cells" in dk.markdown(sc)


def test_triage_stump_finds_a_dose_split_and_reports_a_negative():
    # malignant exactly when c > 1: the dose features separate it (flat: x is the same in every arm, so they do not).
    # E1 has seeds 1-7, the other cells 1-3, as in the logs: "seven" scores the E1 cells only
    def runs_with(dose_dependent_x):
        runs = {}
        for label, (name, b1, b2, h, cs) in CELLS.items():
            for k in range(1, 8) if label.startswith("E1") else (1, 2, 3):
                arms = {}
                for c in (1, *cs):
                    s = c**2 if dose_dependent_x else 1.0
                    arms[c] = (0.01 * s, 3.0 * s, 300.0 * s, 0.5, 0.0 if c == 1 else 0.5)
                runs[name.format(k)] = _res(arms)
        return runs

    sc = tfs.score(runs_with(True))
    for scope, (benign, seeds) in (("seven", (14, 7)), ("all", (32, 7))):
        v = sc["floor"][scope]
        assert v["testable"] and v["acc"] == 1.0 and v["beats_majority"] and len(v["seeds"]) == seeds
        assert v["confusion"] == [[benign, 0], [0, 2 * benign]]
    assert "beats" in tfs.markdown(sc) and "7-seed cells" in tfs.markdown(sc)
    flat = tfs.score(runs_with(False))
    assert not flat["floor"]["all"]["beats_majority"] and "negative result" in tfs.markdown(flat)


def test_triage_x_c_matches_prop_3():
    assert tfs.x_c(0.9, 0.95) == pytest.approx(1.70, abs=0.01)


@pytest.mark.skipif(not REAL.is_dir(), reason="committed prereg-v3 results not present")
def test_on_the_committed_prereg_v3_logs(capsys):
    runs = pv.load(str(REAL))
    sc, dsc, tsc = cdk.score(runs), dk.score(runs), tfs.score(runs)
    assert sc["L_a_testable"] > 0 and any(v["n"] for v in dsc["cells"].values()) and tsc["rows"]
    for v in sc["cells"].values():
        for r in v["seeds"].values():
            assert all(0.0 <= r[t]["pi"] <= 1.0 and math.isfinite(r[t]["R_v"]) for t in ("pc", "ln"))
    with capsys.disabled():
        print("\n" + cdk.markdown(sc) + "\n" + dk.markdown(dsc) + "\n" + tfs.markdown(tsc))
