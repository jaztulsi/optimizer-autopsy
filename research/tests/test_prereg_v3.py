"""CPU tests for analysis/prereg_v3.py on synthetic mve results built to hit each prereg-v3 rule."""

import json
import math
from pathlib import Path

import pytest

from research.analysis import prereg_v3 as pv

BSTAR = 2.9
EARLY = -3  # at every probe but the last, an arm sits at EARLY * Y, so reading the wrong probe changes the answer


def _res(step, ys, bstar=BSTAR):
    """A fake mve result: at step 1999 a branch sits at val(B*) + Y; at the earlier probes of the runner's horizons it
    sits at val(B*) + EARLY * Y, and B* itself is 0.5 nats higher."""
    hs = sorted({min(step + h - 1, 1999) for h in (1, 20, 100, 200, 999)} | {1999})

    def val(y):
        return {str(h): bstar + y if h == 1999 else bstar + 0.5 + EARLY * y for h in hs}

    br = {n: {"val": val(y)} for n, y in {"B*": 0.0, **ys}.items()}
    return {"horizons": hs, "branches": br}


def _cell(em, pi, d=0.001, ev=0.002):
    """Arms whose decomposition is D = d, E_m = em, E_v = ev, I = -pi * em."""
    return {"mv": d, "v": d + em, "m": d + ev, "none": d + em + ev - pi * em}


def _e1(step, j, b0=None, em10=0.01, pl0=0.0, bstar=BSTAR):
    """One dose instance. Steps 1000 and 1800 differ, so a wrong step, or a min read as a mean, changes the answer."""
    b0_, pi10, em30, pi30 = {1000: (0.001, 0.8, 0.09, 0.9), 1800: (0.003, 0.75, 0.08, 0.92)}[step]
    b0 = b0_ if b0 is None else b0
    ys = {"B0": b0 + j, "Px1": b0, "Pl_0": pl0}
    # j gives pi and E_m a spread over seeds, else P2 and P3 are constant and the t-test's p is nan
    for c, em, pi in ((10, em10, pi10 + j), (30, em30 * (1 + 3 * j), pi30)):
        y = _cell(em, pi)
        ys[f"Px{c}"] = y["none"]
        ys |= {f"Px{c}|U_{a}@0": y[a] for a in ("m", "v", "mv")}
    return _res(step, ys, bstar)


def _rep(step, j):
    vreset, reset = {1000: (0.05, 0.004), 1800: (0.04, 0.02)}[step]
    return _res(step, {"B0": 0.001, "Bvreset": 0.001 + vreset + j, "Bspam_reset": reset + j, "Bspam_clip": 0.001})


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
    assert sc["excluded"] == {} and sc["S3"]["mean"] == pytest.approx(EARLY * 0.003)  # step 1998
    assert sc["S2"]["by_beta1"][0.9]["mean"] == pytest.approx(0.749)  # seeds 1-3's E1 cell at 1800; no beta1 arms
    assert sc["S2"]["beta1_by_mean_pi"] == [0.9]


def test_primary_statistics_by_hand():
    """Seed 4 (j = 0): each statistic takes its own mean, min or max over steps and doses."""
    runs = _runs()
    st = pv.seed_stats({s: runs[f"s4_inj{s}"] for s in pv.STEPS}, {s: runs[f"s4_repair_inj{s}"] for s in pv.STEPS})
    want = {
        "P1": 0.002,  # mean of 0.001 and 0.003
        "P5": 0.03,  # min of 0.05 and 0.04, less 0.01
        "P2": 0.0055,  # min of pi * E_m - E_v: step 1800, c = 10
        "P3a": 0.25,  # min at step 1800
        "P3b": 0.1,  # min at step 1000
        "P4a": (math.log(9) + math.log(8)) / 2 / math.log(3),
        "P4b": 1 - math.log(0.012 / 0.005) / math.log(3),  # max slope at step 1000
    }
    assert {h: st[h] for h in want} == pytest.approx(want)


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
    assert "seed excluded" in sc["labels"]["s1_repair_inj1800"]["note"] and sc["labels"]["s2_inj1000"]["note"] == ""
    assert "s1_inj1000 (seed excluded: " in pv.markdown(sc)


def test_the_exact_test_is_not_called_a_fail_when_it_cannot_pass():
    runs = _runs()
    for k in (1, 2):
        runs[f"s{k}_inj1000"] = _e1(1000, 0.0, bstar=3.2)  # two seeds excluded leave n = 5
    sc = pv.score(runs, 7)
    p2 = sc["families"]["B"]["P2"]["parts"]["P2"]
    assert p2["n"] == 5 and p2["result"] == "incomplete" and "1/32" in p2["why"] and "p" not in p2
    assert _res_of(sc, "P3") == "not tested"


def test_a_missing_replay_check_is_named():
    runs = _runs()
    assert pv.score(runs, 7)["unchecked"] == []
    del runs["s3_inj1000"]["branches"]["Pl_0"]
    del runs["s5_inj1800"]["branches"]["Pl_0"]["val"]["1819"]
    sc = pv.score(runs, 7)
    assert sc["unchecked"] == ["s3_inj1000", "s5_inj1800"] and sc["excluded"] == {}
    assert "'s3_inj1000'" in pv.markdown(sc)


def test_missing_instance_is_incomplete_not_a_fail():
    runs = _runs()
    del runs["s3_repair_inj1800"]
    sc = pv.score(runs, 7)
    assert _res_of(sc, "P5") == "incomplete" and _res_of(sc, "P1") == "pass"
    assert sc["S3"]["sign_flip_p"] is not None  # S3 reads only the fork from step 1000


def test_a_diverged_arm_counts_as_the_worst_score_and_is_listed():
    assert pv.GUESS == pytest.approx(10.8258, abs=1e-4)
    runs = _runs()
    runs["s3_repair_inj1800"]["branches"]["Bvreset"]["val"]["1999"] = NAN
    runs["s2_inj1000"]["branches"]["Px30|U_v@0"]["val"]["1999"] = float("inf")
    sc = pv.score(runs, 7)
    assert sc["excluded"] == {}  # an arm that diverges is a result, not a broken seed
    worst = pv.GUESS - BSTAR
    assert pv._y(runs["s2_inj1000"], "Px30|U_v@0") == pytest.approx(worst)
    for fam, h in (("A", "P5"), ("B", "P2")):
        part = sc["families"][fam][h]["parts"][h]
        assert part["result"] == "pass" and part["n"] == 7  # a number stands in, so the hypothesis is still tested
    # P5, seed 3: min over steps of Y(Bvreset) - Y(B0) - 0.01, and step 1000 (0.0395) is now the smaller
    assert sc["families"]["A"]["P5"]["parts"]["P5"]["per_seed"][3] == pytest.approx(0.0395)
    assert sc["at_worst"] == {
        "s3_repair_inj1800": {"Bvreset": {"1999": "nan"}},
        "s2_inj1000": {"Px30|U_v@0": {"1999": "inf"}},
    }
    assert sc["labels"]["s3_repair_inj1800"]["arms"]["Bvreset"]["label"] == "diverged"
    md = pv.markdown(sc)
    assert "Scored as the worst score, 10.8258" in md and "Px30|U_v@0" in md
    assert "| B0, c = 1, step 1000 |" in md and "| Px1, c = 1, step 1000 |" in md


@pytest.mark.parametrize(
    "arms",
    [["Px10|U_m@0"], ["Px10|U_v@0"], ["Px10", "Px10|U_m@0"], ["Px10"]],
    ids=["undo-m", "undo-v", "none+undo-m", "none at c=10"],
)
def test_a_stand_in_never_helps_a_ratio_pass(arms):
    runs = _runs()
    for a in arms:
        runs["s2_inj1000"]["branches"][a]["val"]["1999"] = NAN
    st = pv.seed_stats({s: runs[f"s2_inj{s}"] for s in pv.STEPS}, {s: runs[f"s2_repair_inj{s}"] for s in pv.STEPS})
    assert st["P3a"] == pv.UNDEF and st["P3b"] == pv.UNDEF
    if "Px10" in arms:
        assert st["P4b"] == pv.UNDEF
    if "Px10|U_v@0" in arms:
        assert st["P4a"] == pv.UNDEF
    sc = pv.score(runs, 7)
    assert _res_of(sc, "P3") != "pass" and _res_of(sc, "P4") != "pass"


def test_p2_and_p5_use_the_stand_in_and_show_the_count():
    runs = _runs()
    clean = pv.score(runs, 7)
    for h, fam in (("P2", "B"), ("P5", "A")):
        assert clean["families"][fam][h]["parts"][h]["stand_ins"] == {"seeds": 0, "cells": 0}
    runs["s2_inj1000"]["branches"]["Px30|U_v@0"]["val"]["1999"] = NAN
    runs["s3_repair_inj1800"]["branches"]["Bvreset"]["val"]["1999"] = NAN
    sc = pv.score(runs, 7)
    for h, fam in (("P2", "B"), ("P5", "A")):
        part = sc["families"][fam][h]["parts"][h]
        assert part["result"] == "pass" and part["stand_ins"] == {"seeds": 1, "cells": 1}
    assert "stand-ins: 1 seeds, 1 cells" in pv.markdown(sc)


def test_v2_shares_and_equalities_with_a_stand_in_are_undefined():
    assert pv._r(lambda a, b: a / b, pv.Worst(8.0), 2.0) == pv.UNDEF
    assert pv._r(lambda a, b: a / b, 8.0, 2.0) == 4.0
    assert isinstance(pv._tag(lambda a, b: a - b, pv.Worst(8.0), 2.0), pv.Worst)
    d = 100.0
    assert pv._when(d, lambda mv, n: True, pv.Worst(8.0), 1.0, f=pv._r) == pv.UNDEF
    assert pv._when(d, lambda v, n: v > n, pv.Worst(8.0), 1.0) == "holds"  # H-B is a plain comparison


def test_a_loss_above_guessing_is_capped_and_listed():
    res = _res(1000, {"B0": 40.0, "Px1": 7.0})
    assert pv._y(res, "B0") == pytest.approx(pv.GUESS - BSTAR) and isinstance(pv._y(res, "B0"), pv.Worst)
    assert not isinstance(pv._y(res, "Px1"), pv.Worst)  # 9.9 nats is still below guessing
    assert list(pv.at_worst({"x": res})["x"]) == ["B0"]


def test_a_diverged_clean_run_gives_no_number():
    runs = _runs()
    runs["s3_repair_inj1800"]["branches"]["B*"]["val"]["1999"] = NAN
    part = pv.score(runs, 7)["families"]["A"]["P5"]["parts"]["P5"]
    assert part["result"] == "incomplete" and part["why"] == "seed 3: B* diverged (fork from step 1800)"


def test_a_diverged_placebo_stays_out_of_the_floor():
    res = _res(1000, _floor(1e-4))
    base = pv.floor(res)
    next(b for n, b in res["branches"].items() if n.startswith("Pl_w#"))["val"]["1999"] = NAN
    assert pv.floor(res)["k"] == base["k"] - 1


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


# --- secondary analyses: v2's H-A..H-F, the chaos labels and S1 ---

V2 = Path(__file__).resolve().parents[2] / "results" / "mi300x_2026-11-10"


def _json(pattern):
    (path,) = V2.glob(pattern)
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def seed0():
    """The committed v2 runs (seed 0). The step-1000 dose run has no placebos, so it takes those of the stage-4 floor
    run forked from the same trunk and step: first check that the two clean runs are identical."""
    runs = {}
    for s in pv.STEPS:
        runs[f"s0_inj{s}"] = _json(f"2026-11-10_prereg_v2/main_inj{s}/*_core.json")
        runs[f"s0_repair_inj{s}"] = _json(f"2026-11-10_prereg_v2/repair_inj{s}/*_repair.json")
    chaos, core = _json("2026-11-10_stages/stage4/inj1000_w/*_chaos.json"), runs["s0_inj1000"]
    assert chaos["horizons"] == core["horizons"]
    assert chaos["branches"]["B*"]["val"] == core["branches"]["B*"]["val"]
    core["branches"] |= {n: b for n, b in chaos["branches"].items() if n.startswith("Pl_")}
    return runs


def _by_step(runs, kind, k=0):
    return {s: runs[f"s{k}_{kind}{s}"] for s in pv.STEPS}


def test_v2_json_gives_the_recorded_floors_and_effects(seed0):
    f1000, f1800 = (pv.floor(seed0[f"s0_inj{s}"]) for s in pv.STEPS)
    assert f1000 == {"sigma": pytest.approx(4.014646e-7, rel=1e-4), "k": 8}
    assert f1800 == {"sigma": pytest.approx(2.7086e-8, rel=1e-4), "k": 16}
    assert pv._y(seed0["s0_inj1800"], "Px1") / f1800["sigma"] == pytest.approx(89721, rel=1e-3)  # sealed.json's d
    assert pv.exclusion(_by_step(seed0, "inj")) is None  # Pl_0 replays B*, and the clean run is in range


def test_v2_json_gives_the_primary_statistics(seed0):
    st = pv.seed_stats(_by_step(seed0, "inj"), _by_step(seed0, "repair_inj"))
    assert abs(st["P1"]) < 0.01
    assert st["P2"] > 0 and st["P4b"] > 0 and st["P5"] > 0
    assert st["P3a"] == pytest.approx(0.177, abs=0.001)  # pi(10) - 0.5 at step 1000
    assert st["P4a"] == pytest.approx(2.13, abs=0.01)


def test_v2_json_gives_the_recorded_verdicts(seed0):
    """docs/prereg_v2_results.md, cut to the steps and doses prereg-v3 runs (no step 160, no c = 3)."""
    v2 = pv.v2_seed(_by_step(seed0, "inj"), _by_step(seed0, "repair_inj"))
    assert {h: r["result"] for h, r in v2.items()} == {
        "H-A": "holds",
        "H-B": "holds",  # v2's failures were at c = 3
        "H-C": "fails",  # c = 1 at step 1800: memory carries 20%
        "H-D": "selective",
        "H-E": "fails",
        "H-F": "fails",
    }
    assert v2["H-A"]["c_star"] == {1000: 10, 1800: 1}
    assert [c for c, w in v2["H-C"]["cells"].items() if w == "fails"] == ["step 1800, c = 1"]
    assert v2["H-B"]["cells"]["step 1000, c = 1"] == "not testable"  # d < 2
    assert v2["H-E"]["cells"]["step 1000"] == "not testable"
    assert v2["H-E"]["closes"][1800]["RML@3"] == pytest.approx(0.681, abs=0.001)


def _v2_made(skip=0.018, edit=0.01, cool=0.02005):
    """A made-up seed, d = 200, where by default every one of v2's hypotheses holds and v acts as a global schedule."""
    e1, rep = {}, {}
    for s in pv.STEPS:
        ys = _floor(1e-4)
        for c in (1, 10, 30):
            ys |= {f"Px{c}": 0.02, f"Px{c}|U_v@0": 0.03, f"Px{c}|U_m@0": 0.01, f"Px{c}|U_mv@0": 0.005}
            ys[f"Px{c}|cool@0"] = cool
        e1[s] = _res(s, ys)
        arms = {"RML@3": 0.003, "RML-cool@3": 0.01, "RML-sel@3": 0.00305}  # the best closes 85%
        rep[s] = _res(s, {"B0": 0.02, "Bskipstep_det": skip} | arms)
        rep[s]["branches"]["RML-sel@3"]["metrics"] = {"v_edit_frac": edit}
    return pv.v2_seed(e1, rep)


@pytest.mark.parametrize(
    "kw, changed",
    [
        ({}, {}),  # the skip closes 10%
        ({"skip": 0.01}, {"H-E": "fails"}),  # the skip closes 50%: the repair half still holds
        ({"edit": 0.03}, {"H-F": "fails"}),  # close enough, but it edits more than 2% of v
        ({"cool": 0.0202}, {"H-D": "selective"}),  # 2 sigma from doing nothing
    ],
)
def test_v2_hypotheses_can_hold_and_fail_for_one_reason(kw, changed):
    want = {h: "holds" for h in ("H-A", "H-B", "H-C", "H-E", "H-F")} | {"H-D": "global"}
    assert {h: r["result"] for h, r in _v2_made(**kw).items()} == want | changed


def test_labels_on_the_v2_json(seed0):
    lab = pv.labels(seed0)
    dose, rep = lab["s0_inj1800"]["arms"], lab["s0_repair_inj1800"]
    assert dose["Px1"]["label"] == "below practical size"  # 0.0024 nats, d about 90,000
    assert dose["Px30"]["label"] == "practical size"
    assert rep["floor_from"] == "s0_inj1800" and rep["k"] == 16  # a repair battery has no placebos of its own
    assert rep["arms"]["B0"] == dose["B0"]  # the same fork in both batteries
    assert not any(n.startswith("Pl_") or n == "B*" for n in dose)


def _floor(sigma):
    return {"Pl_w#0": -sigma, "Pl_w#1": 0.0, "Pl_w#2": sigma}  # their SD is sigma


def _dose(step, pis, coefs, xbar, sigma=1e-4):
    """A dose instance with E_m = 0.01 and the given pi at each dose; xbar is a list, one value per dose."""
    ys = _floor(sigma) | {"Pl_0": 0.0}
    for c, pi in zip(coefs, pis):
        y = _cell(0.01, pi)
        ys |= {f"Px{c:g}": y["none"]} | {f"Px{c:g}|U_{a}@0": y[a] for a in ("m", "v", "mv")}
    res = _res(step, ys)
    for c, x in zip(coefs, xbar):
        res["branches"][f"Px{c:g}"]["metrics"] = {"xbar": x}
    return res


def _e2_runs(pi999=0.8, xbar999=(1.0, 2.0, 3.0)):
    runs = _runs()
    for k in (1, 2, 3):
        for b2, (name, coefs) in pv.E2.items():
            pi, x = (pi999, xbar999) if b2 == 0.999 else (0.8 + 0.01 * k, (1.0, 2.0, 3.0))
            runs[name.format(k)] = _dose(int(name.split("inj")[1]), [pi] * 3, coefs, x)
    return runs


def test_s1():
    s1 = pv.score(_e2_runs(), 7)["S1"]
    assert s1["result"] == "holds" and len(s1["pairs"]) == 27 and s1["tested"] == 21  # x_bar 1 and 3 do not match
    assert s1["pairs"]["beta2 0.95 c = 10 vs 0.999 c = 70.7 (same row)"]["mean"] == pytest.approx(-0.02)
    assert s1["pairs"]["beta2 0.95 c = 1 vs 0.99 c = 67.1"]["result"] == "not testable"
    assert {p["result"] for p in s1["ten_memories"].values()} == {"incomplete"}  # not in this data, and not counted

    s1 = pv.score(_e2_runs(pi999=0.5), 7)["S1"]
    assert s1["result"] == "fails" and s1["pairs"]["beta2 0.95 c = 1 vs 0.99 c = 1 (same row)"]["result"] == "holds"

    s1 = pv.score(_e2_runs(pi999=0.5, xbar999=(2.1, 4.2, 6.3)), 7)["S1"]  # no row matches, but doses across rows do
    assert s1["pairs"]["beta2 0.95 c = 10 vs 0.999 c = 70.7 (same row)"]["result"] == "not testable"
    assert s1["pairs"]["beta2 0.95 c = 10 vs 0.999 c = 1"]["result"] == "fails" and s1["result"] == "fails"

    sc = pv.score(_e2_runs(pi999=0.5, xbar999=(10.0, 20.0, 30.0)), 7)  # beta2 = 0.999 matches nothing
    assert sc["S1"]["result"] == "partly testable"
    assert "## S1: partly testable (7 of 27 pairs tested)" in pv.markdown(sc)


def test_s1_undefined_missing_and_failed_replay():
    runs = _e2_runs()
    arm = runs["s1_b2_0.99_inj1900"]["branches"]
    arm["Px1|U_v@0"]["val"] = dict(arm["Px1|U_mv@0"]["val"])  # E_m = 0, so pi is undefined
    del runs["s2_b2_0.95_inj1980"]["branches"]["Px30|U_m@0"]
    pairs = pv.score(runs, 7)["S1"]["pairs"]
    assert pairs["beta2 0.95 c = 1 vs 0.99 c = 1 (same row)"]["result"] == "fails"
    assert pairs["beta2 0.95 c = 30 vs 0.99 c = 67.1 (same row)"]["result"] == "incomplete"

    runs = _e2_runs()
    runs["s1_b2_0.95_inj1980"]["branches"]["Pl_0"]["val"]["1999"] += 1e-9
    sc = pv.score(runs, 7)
    assert list(sc["dropped"]) == ["s1_b2_0.95_inj1980"] and sc["S1"]["result"] == "incomplete"


def test_s2_drops_failed_replays_and_shows_the_shared_seeds():
    runs = _runs()  # beta1 = 0.9 has pi 0.7485, 0.749, 0.7495
    for k in (1, 2, 3):
        for b1, pi in ((0.8, 1.0 if k == 3 else 0.7), (0.95, 0.76)):
            runs[f"s{k}_b1_{b1}"] = _dose(1800, [pi] * 3, (1, 10, 30), (1.0, 2.0, 3.0))
    sc = pv.score(runs, 7)
    assert sc["S2"]["beta1_by_mean_pi"] == [0.9, 0.95, 0.8] and sc["S2"]["shared_seeds"] == [1, 2, 3]

    runs["s3_b1_0.95"]["branches"]["B*"]["val"]["1999"] = NAN
    sc = pv.score(runs, 7)
    assert sc["dropped"] == {"s3_b1_0.95": "B* diverged (fork from step 1800)"}  # the clean run, not the replay
    assert sc["S2"]["by_beta1"][0.95]["n"] == 2 and sc["S2"]["beta1_by_mean_pi"] == [0.9, 0.95, 0.8]
    assert sc["S2"]["shared_seeds"] == [1, 2] and sc["S2"]["beta1_on_shared_seeds"] == [0.8, 0.9, 0.95]
    assert sc["labels"]["s3_b1_0.95"]["note"] and sc["V2"]["H-A2"][3]["result"] == "incomplete"


def test_h_a2_uses_each_arms_own_floor():
    lo, hi = _res(1800, {"Px10": 0.02} | _floor(1e-3)), _res(1800, {"Px10": 0.01} | _floor(1e-4))
    r = pv.h_a2(lo, hi)
    assert r["d"] == [pytest.approx(20), pytest.approx(100)] and r["sigma"] == pytest.approx([1e-3, 1e-4])
    assert r["result"] == "holds" and r["Y_order"] == "fails"
    assert pv.h_a2(lo, None)["result"] == "incomplete"


def test_v2_tally():
    assert pv._tally(["holds", "not testable"]) == "holds"
    assert pv._tally(["not testable"]) == "not testable"  # never counted as holding
    assert pv._tally(["holds", None]) == "incomplete"
    assert pv._tally(["fails", None]) == "fails"
    assert pv._tally(["global", "selective"]) == "mixed"


def test_labels_and_non_survivors():
    ys = {"a": 0.00015, "b": -0.005, "c": -0.02, "d": NAN} | _floor(1e-4)
    core, rep = _res(1000, ys), _res(1000, {"B0": 0.02})
    core["branches"]["d"]["survival"] = 0
    runs = _runs() | {"s1_inj1000": core, "s1_repair_inj1000": rep, "s1_chaos_inj160": _res(160, _floor(1e-4))}
    lab = pv.labels(runs)
    assert {n: r["label"] for n, r in lab["s1_inj1000"]["arms"].items()} == {
        "a": "within chaos",
        "b": "below practical size",
        "c": "practical size",
        "d": "diverged",
    }
    assert lab["s1_repair_inj1000"]["arms"]["B0"]["label"] == "practical size"
    assert lab["s2_inj1000"]["arms"]["B0"]["label"] == "no floor"
    assert "s1_chaos_inj160" not in lab
    sc = pv.score(runs, 7)
    assert sc["non_survivors"] == {"s1_inj1000": ["d"]}
    md = pv.markdown(sc)
    assert "diverged: d" in md and "Non-survivors: {'s1_inj1000': ['d']}" in md and "## S1: incomplete" in md


def test_diverged_names_the_fork_step_not_the_first_probe():
    res = _res(1900, {"Px1": 0.0}, bstar=NAN) | {"horizons": [1909, 1949, 1999]}  # only the clean run is named now
    assert "fork from step 1909" in pv._y(res, "Px1")  # no stamp: the first probe is all there is
    res["stamp"] = {"argv": ["mve.py", "--inject-step", "1900"]}
    assert "fork from step 1900" in pv._y(res, "Px1")
