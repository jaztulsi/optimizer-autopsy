"""Scores the committed Kaggle T4 module-level 2^3 results (results/kaggle_module_2x3_2026-12-22) with
autopsy/analyze_module2x3.py and prints every table to the CI log. CUDA T4 numbers: never pool them with MI300X.

The scoring is the script's own. The one addition is a printed sensitivity: the floor as the SD of all placebo Ys
pooled across seeds, beside the script's primary floor (the RMS of the per-seed placebo SDs). It changes no verdict.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from research.analysis.prereg_v3 import _y
from research.autopsy import analyze_module2x3 as an

ROOT = Path(__file__).resolve().parents[2] / "results" / "kaggle_module_2x3_2026-12-22"
SEEDS = list(range(1, 8))


def g(x, f=".4g"):
    return "—" if x is None else (format(x, f) if isinstance(x, float) else str(x))


def placebos(root) -> dict:
    """{seed: [Y(Pl_w#k)]} for the gated M2x3 jobs."""
    return {s: [_y(r, f"Pl_w#{k}") for k in range(4)] for s, r in an.jobs(str(root), "M2x3", {}).items()}


@pytest.fixture(scope="module")
def out():
    if not ROOT.is_dir():
        pytest.fail(f"{ROOT} is missing")
    return an.analyze(str(ROOT))


def test_gates_and_replay(out):
    """Every job ran under its session's PASS gate, and Pl_0 equals B* bitwise in every seed."""
    assert out["refused"] == {}, out["refused"]
    assert out["factorial"]["seeds"] == SEEDS
    assert out["ceiling"]["seeds"] == SEEDS


def test_print_tables(out, capsys):
    f, c, b = out["factorial"], out["ceiling"], out["blind_step"]
    sig = f["sigma_chaos"]
    pl = placebos(ROOT)
    flat = [y for ys in pl.values() for y in ys]
    sd_all = float(np.std(flat, ddof=1))
    per_seed = [float(np.std(ys, ddof=1)) for ys in pl.values()]
    within = math.sqrt(sum(s * s * 3 for s in per_seed) / (3 * len(per_seed)))
    lines = [
        "",
        "=" * 100,
        f"MODULE 2^3, Kaggle T4 (CUDA; never pool with MI300X). {out['platform']}",
        f"refused jobs: {out['refused'] or 'none'}",
        f"factorial seeds: {f['seeds']}; echo seeds: {c['seeds']}; blind-step seeds: {b['seeds']}",
        "",
        "## Placebo floor (s + 300)",
        "| seed | Pl_w#0 | Pl_w#1 | Pl_w#2 | Pl_w#3 | SD |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {s} | " + " | ".join(g(y) for y in ys) + f" | {g(sd)} |" for (s, ys), sd in zip(pl.items(), per_seed)]
    lines += [
        f"primary sigma_chaos (RMS of per-seed SDs, the script's floor): {g(sig)}",
        f"sensitivity, pooled within-seed SD: {g(within)} (equals the RMS when every seed has 4 placebos)",
        f"sensitivity, SD of all {len(flat)} placebo Ys pooled across seeds: {g(sd_all)}",
        "",
        "## Y(a) = val(arm) - val(B*) at s + 300 (a = QKV MLP LN; 1 = keeps the spiked moments)",
        "| seed | " + " | ".join("".join(map(str, a)) for a in an.CELLS) + " | full U_mv |",
        "|---|" + "---|" * 9,
    ]
    for s, p in f["per_seed"].items():
        ys = [g(p["Y"]["".join(map(str, a))]) for a in an.CELLS] + [g(p["Y"]["full"])]
        lines.append(f"| {s} | " + " | ".join(ys) + " |")

    def effect_table(effects, title):
        rows = [
            title,
            "| effect | mean | median | 95% CI | sign-flip p | |mean|/sigma | real (RMS floor) | real (all-SD floor) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, e in effects.items():
            real_all = abs(e["mean"]) > 2 * sd_all and e["p"] < 0.05
            ci = f"[{g(e['ci95'][0])}, {g(e['ci95'][1])}]"
            ratio = abs(e["mean"]) / sig if sig else None
            rows.append(
                f"| {k} | {g(e['mean'])} | {g(e['median'])} | {ci} | {g(e['p'])} | {g(ratio, '.3g')} "
                f"| {e['real']} | {real_all} |"
            )
        return rows

    lines += [""] + effect_table(f["effects"], "## Effects at s + 300 (main, 2-way, 3-way, Shapley, total, outside)")
    lines.append("outside = Y(000) - Y(full U_mv): damage held by attn.c_proj, wte, wpe (no group attributed)")
    for h, eff in out["secondary_horizons"].items():
        lines += [""] + effect_table(eff, f"## Secondary horizon s + {h} (reported, not scored)")
    lines += [
        "",
        f"## Echo ceiling (ride-along a): echo / D_eff, D_eff = damage_law.echo(1e9, lrs); verdict: {c['verdict']}",
        "rule: holds if every ratio <= 1.05 and every ratio at z >= 300 >= 0.90; broken if any > 1.10",
        "| seed | " + " | ".join(f"z={z} echo | D_eff | ratio" for z in an.ECHO_Z) + " |",
        "|---|" + "---|" * (3 * len(an.ECHO_Z)),
    ]
    for s, row in c["per_seed"].items():
        cells = [row[str(z)] for z in an.ECHO_Z]
        cells = [f"{g(x['echo'])} | {g(x['D_eff'])} | {x['ratio']:.4f}" for x in cells]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Blind step (ride-along b): k = first age where B0's sum m^2/sum v crosses below B*'s",
        "| seed | k | k* | k_kappa | testable |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {s} | {g(p['k'])} | {g(p['k_star'], '.3g')} | {g(p['k_kappa'], '.3g')} | {p['testable']} |"
        for s, p in b["per_seed"].items()
    ]
    lines += [
        f"testable: {b['testable']}; hits |k - k*| <= 1: {b['hits_within_1']}; "
        f"mean |k - k*|: {g(b['mean_abs_k_minus_kstar'])}; mean |k - k_kappa|: {g(b['mean_abs_k_minus_kappa'])}; "
        f"exact value rescued: {b['exact_value_rescued']}",
        f"note: {b['note']}",
        "=" * 100,
    ]
    with capsys.disabled():
        print("\n".join(lines))
    assert sig is not None and sig > 0
