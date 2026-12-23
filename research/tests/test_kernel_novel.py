"""CPU checks for research/theory/kernel_novel.py, then the script once on the committed prereg-v3 logs, printing its
tables into the CI log."""

from pathlib import Path

import numpy as np
import pytest

from research.analysis import prereg_v3 as pv
from research.theory import coarse_dose_kernel as cdk
from research.theory import kernel_fix as kf
from research.theory import kernel_novel as kn
from research.theory.fit_kernel import CELLS

REAL = Path(__file__).resolve().parents[2] / "results" / "mi300x_2026-12-19" / "prereg_v3"
Q, XBAR = (1.12e-2, 2.87, 2.26e4), 1.74e5  # seed 1, step 1000, Px10 as logged
B = (0.9, 0.95, 999)


def _wnd(w, xs, b1, b2, h):
    nds = [kn.nd(x, b1, b2, h) for x in xs]
    ws = [kn.weight(w, x, b1, b2) for x in xs]
    return [a * n for a, (n, _) in zip(ws, nds)], [a * d for a, (_, d) in zip(ws, nds)]


def test_nd_is_kernel_fix_terms():
    for _, b1, b2, h, _ in CELLS.values():
        xs = [0.0, 0.5, 30.0, 1e5]
        for x, n, d in zip(xs, *kn.nd(xs, b1, b2, h)):
            _, _, n0, d0 = kf.terms([(x, 1.0)], b1, b2, h)[0]
            assert (n, d) == pytest.approx((n0, d0), rel=1e-9, abs=1e-15)


def test_pi_rises_with_dose_in_every_cell():
    assert all(kn.monotone(b1, b2, h) for _, b1, b2, h, _ in CELLS.values())


def test_bracket_holds_the_pc_law_and_the_mean_only_narrows_it():
    xs = kn.parts(Q)
    bs = cdk.bins_pc(*Q)  # a law with the logged quantiles, so inside the bracket
    for w in kn.WEIGHTS:
        wn, wd = _wnd(w, xs, *B)
        lo, hi = kn.bracket(xs, wn, wd)
        pc = kn.pi_points([x for x, _ in bs], [p for _, p in bs], w, *B)
        assert lo - 1e-9 <= pc <= hi + 1e-9
        mlo, mhi = kn.bracket(xs, wn, wd, XBAR)
        assert lo - 1e-6 <= mlo <= mhi <= hi + 1e-6
    assert kn.bracket(xs, *_wnd("x", xs, *B))[1] > 0.999  # flat curvature, free tail: sup pi = 1
    assert kn.bracket(xs, *_wnd("count", xs, *B), 1.0) is None  # no law has these quantiles and mean 1


def test_maxent_meets_its_constraints():
    lam = kn.maxent_lam(Q, XBAR)
    xs, ps = kn.maxent_points(Q, lam, n=20000)
    assert ps.sum() == pytest.approx(1)
    assert float((xs * ps).sum()) == pytest.approx(XBAR, rel=1e-3)
    for q, share in zip(Q, (0.1, 0.5, 0.9)):
        assert ps[xs <= q].sum() == pytest.approx(share)
    assert kn.maxent_lam(Q, 1.0) is None


def test_coupled_curvature_lets_pi_leave_the_unit_interval():
    b1, b2, h = 0.9, 0.95, 199
    x = np.array([1.0, 100.0])
    z = np.sqrt(x / (1 - b2)) * np.array([1.0, -1.0])
    a_n, a_v, a_mv = (z * np.array([kf.areas(xi, b1, b2, h)[k] for xi in x]) for k in range(3))

    def pi(hess):
        y = lambda a: a @ hess @ a / 2  # noqa: E731
        return 1 - (y(a_n) - y(a_mv)) / (y(a_v) - y(a_mv))

    assert 0 <= pi(np.diag([3.0, 0.2])) <= 1  # diagonal curvature: inside the hull
    nz = z / np.linalg.norm(z)
    hess = np.eye(2) - (1 - 1e-6) * np.outer(nz, nz)  # PSD, eigenvalues 1 and 1e-6
    assert np.linalg.eigvalsh(hess).min() > 0
    assert not 0 <= pi(hess) <= 1


@pytest.mark.skipif(not REAL.is_dir(), reason="committed prereg-v3 results not present")
def test_on_the_committed_prereg_v3_logs(capsys):
    cells = kn.score(pv.load(str(REAL)))
    assert sum(len(c["rows"]) for c in cells.values()) == 64
    with capsys.disabled():
        print("\n" + kn.markdown(cells))
