"""CPU checks for research/theory/kernel_fix.py, then the script once on the committed prereg-v3 logs, printing its
tables into the CI log."""

from pathlib import Path

import pytest

from research.analysis import prereg_v3 as pv
from research.theory import coarse_dose_kernel as cdk
from research.theory import kernel_fix as kf
from research.theory.fit_kernel import CELLS

REAL = Path(__file__).resolve().parents[2] / "results" / "mi300x_2026-12-19" / "prereg_v3"
Q = (1.12e-2, 2.87, 2.26e4)  # seed 1, step 1000, Px10 as logged


def _pi(x, b1, b2, h, **kw):
    a_n, a_v, a_mv = kf.areas(x, b1, b2, h, **kw)
    return 1 - (a_n**2 - a_mv**2) / (a_v**2 - a_mv**2)


def test_areas_without_eps_or_fill_are_coarse_dose_kernels():
    for x in (0.0, 0.3, 50.0, 1e6):
        for _, b1, b2, h, _ in CELLS.values():
            assert kf.areas(x, b1, b2, h) == pytest.approx(cdk.areas(x, b1, b2, h), rel=1e-12, abs=1e-15)


def test_eps_and_v_fill_both_lower_pi():
    for x in (1.0, 100.0, 1e4):
        for _, b1, b2, h, _ in CELLS.values():
            p = [_pi(x, b1, b2, h, rho=r) for r in (0.0, 0.3, 1.0, 3.0)]
            assert all(a > b for a, b in zip(p, p[1:]))
    assert _pi(100.0, 0.9, 0.999, 999, t=1000) < _pi(100.0, 0.9, 0.999, 999)
    assert _pi(100.0, 0.9, 0.95, 199, t=1800) == pytest.approx(_pi(100.0, 0.9, 0.95, 199), abs=1e-12)


def test_quantile_functions_honour_the_logged_quantiles():
    f = kf.qf_pc(*Q)
    for p, q in zip((0.1, 0.5, 0.9), Q):
        assert f(p) == pytest.approx(q)
    for a, b in zip(kf.bins(kf.qf_ln(*Q), cdk.LN_BINS), cdk.bins_ln(*Q), strict=True):
        assert a == pytest.approx(b)


def test_alpha_star_recovers_a_planted_weight_exponent():
    tm = kf.terms(cdk.bins_pc(*Q), 0.9, 0.95, 999)
    assert kf.pi_agg(tm, lambda x: x**0.0) == pytest.approx(kf.pi_agg(tm, lambda x: 1.0))
    lo, hi = (kf.pi_agg(tm, lambda x, a=a: x**a) for a in (0.0, 1.0))
    assert lo < hi  # weight on large x raises pi_agg
    assert kf.alpha_star(tm, kf.pi_agg(tm, lambda x: x**0.4)) == pytest.approx(0.4, abs=1e-6)
    assert kf.alpha_star(tm, 1.5) is None


@pytest.mark.skipif(not REAL.is_dir(), reason="committed prereg-v3 results not present")
def test_on_the_committed_prereg_v3_logs(capsys):
    cells = kf.score(pv.load(str(REAL)))
    rows = [r for c in cells.values() for r in c["rows"]]
    assert len(rows) == 64  # PR #77's seed-cells
    b = {label: v[1:3] for label, v in CELLS.items()}
    for (label, _), c in cells.items():
        for r in c["rows"]:  # the base is PR #77's rule
            assert r["base"] == pytest.approx(cdk.binned(cdk.bins_pc(*r["q"]), *b[label], CELLS[label][3])["pi"])
    with capsys.disabled():
        print("\n" + kf.markdown(cells))
