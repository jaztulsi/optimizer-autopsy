"""CPU tests for autopsy/analyze_module2x3.py on synthetic Kaggle results folders."""

import json
import math

import pytest

from research.analysis.damage_law import echo
from research.autopsy import analyze_module2x3 as an

H = [1019, 1099, 1299]
BSTAR = 3.0
LRS = [3e-4] * 60


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _m2x3(seed, y, pl0=0.0, b0_ratio=None, bs_ratio=None):
    """An mve module2x3 result: arm a sits at val(B*) + y(a) at every probe; placebos jitter by 1e-4."""
    ys = {an.arm(a): y(a) for a in an.CELLS} | {"Px30|U_mv@0": y("full"), "Pl_0": pl0, "B0": y((1, 1, 1))}
    ys |= {f"Pl_w#{k}": (k - 1.5) * 1e-4 for k in range(4)}
    br = {"B*": {"val": {str(h): BSTAR for h in H}}}
    br |= {n: {"val": {str(h): BSTAR + v for h in H}} for n, v in ys.items()}
    if b0_ratio:
        br["B0"]["ratio"], br["B*"]["ratio"] = b0_ratio, bs_ratio
    return {"stamp": {"cfg": {"seed": seed, "optim": {"betas": [0.9, 0.95]}}}, "horizons": H, "branches": br}


def _echo(ratios):
    """An mve echo result whose none-arm echo is ratios[z] * D_eff; its own X4 verdict says fail, to be ignored."""
    d = echo(1e9, lrs=LRS)
    cells = {f"none_z{z:g}": {"echo": ratios[z] * d} for z in an.ECHO_Z}
    br = {f"X4_none_z{z:g}+": {"metrics": {"lrs": LRS}} for z in an.ECHO_Z}
    stamp = {"cfg": {"optim": {"betas": [0.9, 0.95]}}}
    return {"stamp": stamp, "branches": br, "echo": {"cells": cells, "verdict": "fail"}}


def _folder(tmp_path, results, session="S1", gates=None):
    """results: {job name: mve result}. Every job is tagged with `session`; gates: {session: PASS}."""
    for s, ok in (gates or {session: True}).items():
        _write(tmp_path / "gates" / f"{s}.json", {"PASS": ok})
    for job, res in results.items():
        _write(tmp_path / job / "session_gate.json", {"session": session})
        _write(tmp_path / job / f"{job}_tag.json", res)
    return str(tmp_path)


def additive(seed):
    f = 1 + 0.1 * seed
    return lambda a: 0.001 * f if a == "full" else f * (0.01 * a[0] + 0.02 * a[1]) + 0.003 * f


def test_additive_effects_shapley_and_outside(tmp_path):
    root = _folder(tmp_path, {f"M2x3_s{s}": _m2x3(s, additive(s)) for s in range(1, 8)})
    out = an.analyze(root)
    fac = out["factorial"]
    assert fac["seeds"] == list(range(1, 8)) and out["refused"] == {}
    e1 = fac["per_seed"][1]["effects"]
    assert e1["qkv"] == pytest.approx(0.011) and e1["mlp"] == pytest.approx(0.022) and e1["ln"] == pytest.approx(0)
    assert e1["qkvxmlp"] == pytest.approx(0) and e1["qkvxmlpxln"] == pytest.approx(0)
    assert e1["shapley_qkv"] == pytest.approx(0.011) and e1["shapley_mlp"] == pytest.approx(0.022)
    assert e1["outside"] == pytest.approx(0.0033 - 0.0011)  # Y(000) - Y(full): wte, wpe, attn.c_proj
    eff = fac["effects"]
    assert eff["qkv"]["real"] and eff["mlp"]["real"] and eff["qkv"]["p"] == 1 / 128
    assert not eff["ln"]["real"]
    assert fac["sigma_chaos"] == pytest.approx(math.sqrt(sum(((k - 1.5) * 1e-4) ** 2 for k in range(4)) / 3))


def test_interaction_splits_shapley_evenly(tmp_path):
    def y(a):
        return 0.0 if a == "full" else 0.04 * a[0] * a[1]

    out = an.analyze(_folder(tmp_path, {"M2x3_s1": _m2x3(1, y)}))
    e = out["factorial"]["per_seed"][1]["effects"]
    assert e["qkv"] == pytest.approx(0.02) and e["qkvxmlp"] == pytest.approx(0.02)
    assert e["shapley_qkv"] == pytest.approx(0.02) and e["shapley_mlp"] == pytest.approx(0.02)
    assert e["shapley_ln"] == pytest.approx(0) and e["total"] == pytest.approx(0.04)


def test_refuses_ungated_jobs(tmp_path):
    res = {f"M2x3_s{s}": _m2x3(s, additive(s)) for s in (1, 2, 3)}
    root = _folder(tmp_path, res, session="S1", gates={"S1": True})
    (tmp_path / "M2x3_s2" / "session_gate.json").unlink()  # no tag
    _write(tmp_path / "M2x3_s3" / "session_gate.json", {"session": "S9"})  # tagged to a session with no gate file
    _write(tmp_path / "gates" / "S8.json", {"PASS": False})
    _write(tmp_path / "M2x3_s4" / "session_gate.json", {"session": "S8"})  # failed gate
    _write(tmp_path / "M2x3_s4" / "x.json", _m2x3(4, additive(4)))
    out = an.analyze(root)
    assert out["factorial"]["seeds"] == [1]
    assert set(out["refused"]) == {"M2x3_s2", "M2x3_s3", "M2x3_s4"}
    assert "not PASS" in out["refused"]["M2x3_s4"]


def test_refuses_failed_replay(tmp_path):
    out = an.analyze(_folder(tmp_path, {"M2x3_s1": _m2x3(1, additive(1), pl0=1e-7)}))
    assert out["factorial"]["seeds"] == [] and "replay" in out["refused"]["M2x3_s1"]


@pytest.mark.parametrize(
    "ratios, verdict",
    [
        ({30: 0.97, 300: 0.99, 3000: 1.0, 30000: 1.0}, "holds"),
        ({30: 0.97, 300: 0.99, 3000: 1.2, 30000: 1.0}, "broken"),
        ({30: 0.97, 300: 0.85, 3000: 1.0, 30000: 1.0}, "neither"),
        ({30: 0.97, 300: 0.99, 3000: 1.07, 30000: 1.0}, "neither"),
    ],
)
def test_ceiling_uses_d_eff_not_x4_verdict(tmp_path, ratios, verdict):
    out = an.analyze(_folder(tmp_path, {"ECHO_s1": _echo(ratios)}))
    assert out["ceiling"]["verdict"] == verdict
    assert out["ceiling"]["per_seed"][1]["30"]["D_eff"] == pytest.approx(3e-4 * _d_sum(60))


def _d_sum(n, b1=0.9, b2=0.95):
    return sum((1 - b1) * (b1 / math.sqrt(b2)) ** k / math.sqrt(1 - b2) for k in range(n))


def test_blind_step_rescue_rule(tmp_path):
    r0, q = 0.2, 0.81 / 0.95
    b0 = [r0 * q**t for t in range(60)]  # spike-dominated: crosses 0.04 between ages 10 and 11
    bs = [0.04] * 60
    res = {f"M2x3_s{s}": _m2x3(s, additive(s), b0_ratio=b0, bs_ratio=bs) for s in range(1, 8)}
    out = an.analyze(_folder(tmp_path, res))["blind_step"]
    p = out["per_seed"][1]
    assert p["k"] == 11 and p["k_star"] == pytest.approx(math.log(0.2) / math.log(q))
    assert p["k_kappa"] == pytest.approx(8.37, abs=0.01) and p["testable"]
    assert out["testable"] == 7 and out["hits_within_1"] == 7 and out["exact_value_rescued"]


def test_blind_step_untestable_when_spike_does_not_dominate(tmp_path):
    b0 = [0.1 * 0.8526**t for t in range(60)]  # below 0.8 R0 at age 0
    out = an.analyze(_folder(tmp_path, {"M2x3_s1": _m2x3(1, additive(1), b0_ratio=b0, bs_ratio=[0.04] * 60)}))
    assert out["blind_step"]["testable"] == 0 and not out["blind_step"]["exact_value_rescued"]
