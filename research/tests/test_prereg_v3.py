"""CPU tests for analysis/prereg_v3.py on synthetic mve results built to hit each prereg-v3 rule."""

import json
import math

import pytest

from research.analysis import prereg_v3 as pv

BSTAR = 2.9


def _res(step, ys, bstar=BSTAR):
    """A fake mve result: every branch sits at val(B*) + Y at every probe the runner's horizons give."""
    hs = sorted({min(step + h - 1, 1999) for h in (1, 20, 100, 200, 999)} | {1999})
    br = {"B*": {"val": {str(h): bstar for h in hs}}}
    br |= {n: {"val": {str(h): bstar + y for h in hs}} for n, y in ys.items()}
    return {"horizons": hs, "branches": br}


def _cell(em, pi, d=0.001, ev=0.002):
    """Arms whose decomposition is D = d, E_m = em, E_v = ev, I = -pi * em."""
    return {"mv": d, "v": d + em, "m": d + ev, "none": d + em + ev - pi * em}


def _e1(step, j, b0=0.001, em10=0.01, pi10=None, pi30=0.9, pl0=0.0, bstar=BSTAR):
    ys = {"B0": b0 + j, "Px1": b0, "Pl_0": pl0}
    pi10 = 0.8 + j if pi10 is None else pi10  # a spread, else P2 and P3 are constant and the t-test's p is nan
    for c, em, pi in ((10, em10, pi10), (30, 0.09 * (1 + 3 * j), pi30)):
        y = _cell(em, pi)
        ys[f"Px{c}"] = y["none"]
        ys |= {f"Px{c}|U_{a}@0": y[a] for a in ("m", "v", "mv")}
    return _res(step, ys, bstar)


def _rep(step, j, vreset=0.05, reset=0.004, clip=0.001):
    return _res(step, {"B0": 0.001, "Bvreset": 0.001 + vreset + j, "Bspam_reset": reset + j, "Bspam_clip": clip})


def _runs(n=7, **kw):
    """n seeds that pass every primary hypothesis; kw overrides _e1 arguments for seed 1 only."""
    runs = {}
    for k in range(1, n + 1):
        j = 0.0005 * (k - 4)  # a spread across seeds, so no interval collapses to a point
        for s in pv.STEPS:
            runs[f"s{k}_inj{s}"] = _e1(s, j, **(kw if k == 1 else {}))
            runs[f"s{k}_repair_inj{s}"] = _rep(s, j)
    return runs


def _res_of(sc, h):
    return {fam: r for f in sc["families"].values() for fam, r in f.items()}[h]["result"]


def test_decomposition_is_exact_and_pi_has_a_floor():
    y = _cell(0.01, 0.8)
    q = pv.decompose(y)
    assert q["D"] + q["E_m"] + q["E_v"] + q["I"] == pytest.approx(y["none"])
    assert q["pi"] == pytest.approx(0.8)
    assert pv.decompose(_cell(0.0015, 0.8))["pi"] == pv.UNDEF  # E_m <= 0.002: not computed, counts against
    assert pv.decompose({"none": None, "m": 0.0, "v": 0.0, "mv": 0.0})["pi"] is None  # missing is not undefined


def test_slope():
    assert pv.slope(0.01, 0.09) == pytest.approx(2.0)
    assert pv.slope(-0.01, 0.09) == pv.UNDEF
    assert pv.slope(None, 0.09) is None


def test_everything_passes_on_the_designed_data():
    sc = pv.score(_runs(), 7)
    for h in ("P1", "P5", "P2", "P3", "P4"):
        assert _res_of(sc, h) == "pass", h
    p2 = sc["families"]["B"]["P2"]["parts"]["P2"]
    assert p2["p"] == 1 / 128 and p2["test"] == "sign-flip" and p2["n"] == 7
    assert sc["excluded"] == {} and sc["S3"]["mean"] == pytest.approx(0.003)
    assert sc["S2"]["by_beta1"][0.9]["mean"] == pytest.approx(0.799)  # seeds 1-3's E1 cell at 1800; no beta1 arms
    assert sc["S2"]["beta1_by_mean_pi"] == [0.9]


def test_a_failure_stops_its_family_only():
    sc = pv.score(_runs(b0=0.05), 7)  # seed 1's real spike leaves 0.05 nats: P1's interval leaves +-0.01
    assert _res_of(sc, "P1") == "fail"
    assert _res_of(sc, "P5") == "not tested"
    assert "p" not in sc["families"]["A"]["P5"]["parts"]["P5"]  # no p for an untested hypothesis
    assert _res_of(sc, "P2") == "pass"  # Family B is tested on its own


def test_an_undefined_pi_counts_against():
    sc = pv.score(_runs(em10=0.001), 7)  # seed 1: E_m(10) below 0.002, so pi(10) is not computed
    p3 = sc["families"]["B"]["P3"]
    assert p3["result"] == "fail" and "[1]" in p3["parts"]["P3a"]["why"]
    assert _res_of(sc, "P4") == "not tested"


def test_cost_rule_switches_to_the_t_test():
    runs = _runs(5)
    assert pv.sign_flip_p([1.0] * 5) == 1 / 32  # the exact test cannot pass alpha = 0.025 with five seeds
    sc = pv.score(runs, 5)
    p2 = sc["families"]["B"]["P2"]["parts"]["P2"]
    assert p2["test"] == "t" and p2["p"] < pv.ALPHA and _res_of(sc, "P2") == "pass"
    assert sc["families"]["A"]["P1"]["parts"]["P1"]["result"] == "pass"  # P1 is two one-sided t-tests either way


NAN = float("nan")


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"pl0": 1e-9}, "Delta==0"),
        ({"pl0": NAN}, "Delta==0"),
        ({"bstar": 3.2}, "clean run"),
        ({"bstar": NAN}, "clean run diverged"),
    ],
)
def test_exclusion(kw, why):
    sc = pv.score(_runs(**kw), 7)
    assert list(sc["excluded"]) == [1] and why in sc["excluded"][1]
    assert sc["families"]["B"]["P2"]["parts"]["P2"]["n"] == 6


def test_missing_instance_is_incomplete_not_a_fail():
    runs = _runs()
    del runs["s3_repair_inj1800"]
    sc = pv.score(runs, 7)
    assert _res_of(sc, "P5") == "incomplete" and _res_of(sc, "P1") == "pass"
    assert sc["S3"]["sign_flip_p"] is not None  # S3 reads only the fork from step 1000


def test_a_diverged_arm_is_named_not_called_missing():
    runs = _runs()
    runs["s3_repair_inj1800"]["branches"]["Bvreset"]["val"]["1999"] = NAN
    runs["s2_inj1000"]["branches"]["Px30|U_v@0"]["val"]["1999"] = NAN
    sc = pv.score(runs, 7)
    assert sc["excluded"] == {}  # an arm that diverges is a result, not a broken seed
    for fam, h, why in (
        ("A", "P5", "seed 3: Bvreset diverged (fork from step 1800)"),
        ("B", "P2", "seed 2: Px30|U_v@0 diverged (fork from step 1000)"),
    ):
        part = sc["families"][fam][h]["parts"][h]
        assert part["result"] == "incomplete" and part["why"] == why
        assert "p" not in part  # no number stands in for it
    md = pv.markdown(sc)
    assert "Px30\\|U_v@0 diverged" in md  # the arm name's "|" must not split a table cell
    assert "| B0, c = 1, step 1000 |" in md and "| Px1, c = 1, step 1000 |" in md


def test_main_reads_the_runner_layout(tmp_path):
    for name, res in _runs().items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "corrupt_batch_core.json").write_text(json.dumps(res))
    with pytest.raises(SystemExit):  # no e1_seeds yet: the cost rule has not run
        pv.main(str(tmp_path), str(tmp_path / "score"))
    (tmp_path / "e1_seeds").write_text("7\n")
    sc = pv.main(str(tmp_path), str(tmp_path / "score"))
    assert _res_of(sc, "P4") == "pass"
    saved = json.loads((tmp_path / "score" / "score.json").read_text())
    assert saved["families"]["A"]["P1"]["result"] == "pass" and math.isfinite(saved["S3"]["mean"])
    assert "| P2 | pass |" in (tmp_path / "score" / "score.md").read_text()
