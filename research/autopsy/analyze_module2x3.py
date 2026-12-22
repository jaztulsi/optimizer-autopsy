"""Scores the module-level 2^3 batch (docs/research/spec_module_2x3.md) from the Kaggle runner's results folder.

    python -m research.autopsy.analyze_module2x3 RESULTS_DIR [--out summary.json]

RESULTS_DIR is the unzipped kaggle_module_2x3_results: gates/<session>.json and one folder per job (M2x3_s<n>,
ECHO_s<n>), each with session_gate.json and mve's result JSON. A job counts only if its session_gate.json names a
session whose gates/<session>.json says PASS; every other job is listed under "refused" with the reason.

Scored, as the spec fixes them: the 2^3 effects (main effects, interactions, Shapley shares, the outside share held by
wte, wpe and attn.c_proj) at s + 300; ride-along (a), the echo against D_eff (never the echo JSON's own X4 verdict);
ride-along (b), the blind step against k* and 8.4. CUDA T4 numbers: never pool them with MI300X results.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import re

import numpy as np

from research.analysis.damage_law import echo
from research.analysis.prereg_v3 import Diverged, _y, floor
from research.analysis.stats import paired_bootstrap, sign_flip_p

GROUPS = ("qkv", "mlp", "ln")
CELLS = list(itertools.product((0, 1), repeat=3))
ECHO_Z = (30, 300, 3000, 30000)
AGES = 60


def arm(a, c=30) -> str:
    """mve's branch name for hybrid a = (a_QKV, a_MLP, a_LN); 111 is the unrepaired plant."""
    return f"Px{c:g}" if a == (1, 1, 1) else f"Px{c:g}|G{''.join(map(str, a))}@0"


def gate(root: str, job: str) -> str | None:
    """None if `job` ran under a PASS gate of its own session, else why not."""
    try:
        with open(os.path.join(job, "session_gate.json")) as f:
            session = json.load(f)["session"]
    except (OSError, ValueError, KeyError):
        return "no session_gate.json"
    try:
        with open(os.path.join(root, "gates", f"{session}.json")) as f:
            ok = json.load(f).get("PASS") is True
    except (OSError, ValueError):
        return f"gates/{session}.json missing or unreadable"
    return None if ok else f"gates/{session}.json is not PASS"


def jobs(root: str, kind: str, refused: dict) -> dict:
    """{seed: mve result} for the gated jobs `<kind>_s<n>`; the others go into `refused`."""
    out = {}
    for job in sorted(glob.glob(os.path.join(root, f"{kind}_s*"))):
        m = re.fullmatch(rf"{kind}_s(\d+)", os.path.basename(job))
        if not m or not os.path.isdir(job):
            continue
        why = gate(root, job)
        files = [p for p in glob.glob(os.path.join(job, "*.json")) if not p.endswith("session_gate.json")]
        if why is None and len(files) != 1:
            why = f"{len(files)} result JSONs, expected 1"
        if why:
            refused[os.path.basename(job)] = why
            continue
        with open(files[0]) as f:
            out[int(m.group(1))] = json.load(f)
    return out


def betas(res) -> tuple[float, float]:
    return tuple(res.get("stamp", {}).get("cfg", {}).get("optim", {}).get("betas", (0.9, 0.95)))


def effects(y: dict) -> dict:
    """One seed's 2^3 effects from y = {a: Y(a)} plus y["full"] = Y(Px30|U_mv@0)."""
    sign = {a: [2 * x - 1 for x in a] for a in CELLS}
    out = {}
    for k in (1, 2, 3):
        for gs in itertools.combinations(range(3), k):
            key = "x".join(GROUPS[g] for g in gs)
            out[key] = sum(y[a] * math.prod(sign[a][g] for g in gs) for a in CELLS) / 4

    def v(s):  # value of coalition s (the groups that keep B0's moments)
        return y[tuple(int(g in s) for g in range(3))]

    for g in range(3):
        rest = [h for h in range(3) if h != g]
        subsets = [(), (rest[0],), (rest[1],), tuple(rest)]
        out[f"shapley_{GROUPS[g]}"] = sum(
            w * (v((*s, g)) - v(s)) for w, s in zip((1 / 3, 1 / 6, 1 / 6, 1 / 3), subsets)
        )
    total = y[(1, 1, 1)] - y[(0, 0, 0)]
    if not math.isclose(sum(out[f"shapley_{g}"] for g in GROUPS), total, rel_tol=1e-9, abs_tol=1e-12):
        raise AssertionError("Shapley shares do not sum to Y(111) - Y(000)")
    out["total"] = total
    out["outside"] = y[(0, 0, 0)] - y["full"]
    return out


def across(x: list[float], sigma: float | None) -> dict:
    """Across seeds: real only if |mean| > 2 sigma and the exact one-sided sign-flip p < 0.05 (spec, Analysis)."""
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    p = sign_flip_p(x if mean >= 0 else -x)
    ci = paired_bootstrap(x, np.zeros_like(x))
    real = sigma is not None and abs(mean) > 2 * sigma and p < 0.05
    return {"mean": mean, "median": float(np.median(x)), "ci95": [ci["lo"], ci["hi"]], "p": p, "real": real}


def factorial(runs: dict, refused: dict, horizon: int | None = None) -> dict:
    per, sig = {}, []
    for seed, res in sorted(runs.items()):
        names = {a: arm(a) for a in CELLS} | {"full": "Px30|U_mv@0", "Pl_0": "Pl_0"}
        y = {k: _y(res, n, horizon) for k, n in names.items()}
        bad = [names[k] for k, v in y.items() if v is None or isinstance(v, Diverged)]
        if bad:
            refused[f"M2x3_s{seed}"] = f"missing or diverged: {', '.join(bad)}"
            continue
        if y.pop("Pl_0") != 0.0:  # the replay check: Pl_0 is B* run again, so it must match bitwise
            refused[f"M2x3_s{seed}"] = "Pl_0 differs from B* (replay check)"
            continue
        per[seed] = {"Y": {"".join(map(str, a)): y[a] for a in CELLS} | {"full": y["full"]}, "effects": effects(y)}
        sig.append(floor(res)["sigma"])
    sig = [s for s in sig if s is not None]
    # ponytail: one floor for all seeds, the RMS of each seed's placebo SD
    sigma = math.sqrt(sum(s * s for s in sig) / len(sig)) if sig else None
    keys = next(iter(per.values()))["effects"].keys() if per else []
    return {
        "seeds": sorted(per),
        "sigma_chaos": sigma,
        "per_seed": per,
        "effects": {k: across([p["effects"][k] for p in per.values()], sigma) for k in keys} if len(per) > 1 else {},
        "note": "outside = damage held by wte, wpe and attn.c_proj (not attributed to any group)",
    }


def ceiling(runs: dict, refused: dict) -> dict:
    """Ride-along (a): echo / D_eff per seed and z, D_eff = damage_law.echo(1e9, lrs) with the fork's own lrs."""
    per = {}
    for seed, res in sorted(runs.items()):
        try:
            cells = res["echo"]["cells"]
            row = {}
            for z in ECHO_Z:
                lrs = res["branches"][f"X4_none_z{z:g}+"]["metrics"]["lrs"]
                d_eff = echo(1e9, betas=betas(res), lrs=lrs)
                e = cells[f"none_z{z:g}"]["echo"]
                row[str(z)] = {"echo": e, "D_eff": d_eff, "ratio": e / d_eff}
        except (KeyError, TypeError, ZeroDivisionError):
            refused[f"ECHO_s{seed}"] = "echo cells or lrs missing"
            continue
        per[seed] = row
    r = [(int(z), c["ratio"]) for row in per.values() for z, c in row.items()]
    if not r:
        verdict = "no data"
    elif any(q > 1.10 for _, q in r):
        verdict = "broken"
    elif all(q <= 1.05 for _, q in r) and all(q >= 0.90 for z, q in r if z >= 300):
        verdict = "holds"
    else:
        verdict = "neither"
    return {"seeds": sorted(per), "per_seed": per, "verdict": verdict}


def blind_step(runs: dict) -> dict:
    """Ride-along (b): k = first age t >= 1 where B0's sum m^2 / sum v crosses below B*'s (head_to_head.py:149)."""
    per = {}
    for seed, res in sorted(runs.items()):
        b1, b2 = betas(res)
        r0, rate = (1 - b1) ** 2 / (1 - b2), math.log(b1 * b1 / b2)
        k_kappa = math.log((1 - b1) / (1 + b1) / r0) / rate
        try:
            b0, bs = res["branches"]["B0"]["ratio"], res["branches"]["B*"]["ratio"]
        except KeyError:
            continue
        n = min(len(b0), len(bs), AGES)
        k = next((t for t in range(1, n) if b0[t] < bs[t] and b0[t - 1] >= bs[t - 1]), None)
        k_star = math.log(bs[0] / r0) / rate
        per[seed] = {"k": k, "k_star": k_star, "k_kappa": k_kappa, "testable": b0[0] >= 0.8 * r0}
    ok = [p for p in per.values() if p["testable"] and p["k"] is not None]
    hits = sum(abs(p["k"] - p["k_star"]) <= 1 for p in ok)
    def mean(key):
        return sum(abs(p["k"] - p[key]) for p in ok) / len(ok) if ok else None

    rescued = bool(ok) and hits >= 6 and mean("k_star") < mean("k_kappa")
    return {
        "seeds": sorted(per),
        "per_seed": per,
        "testable": sum(p["testable"] for p in per.values()),
        "hits_within_1": hits,
        "mean_abs_k_minus_kstar": mean("k_star"),
        "mean_abs_k_minus_kappa": mean("k_kappa"),
        "exact_value_rescued": rescued,
        "note": "one dose (c = 30): invariance across doses is not tested here",
    }


def analyze(root: str) -> dict:
    refused: dict = {}
    m2x3, ech = jobs(root, "M2x3", refused), jobs(root, "ECHO", refused)
    return {
        "platform": "CUDA, Kaggle T4: never pool with MI300X results",
        "spec": "docs/research/spec_module_2x3.md",
        "factorial": factorial(m2x3, refused),
        "secondary_horizons": {
            str(h): factorial(m2x3, {}, 1000 + h - 1)["effects"] for h in (20, 100)
        },  # spec: reported, not scored
        "ceiling": ceiling(ech, refused),
        "blind_step": blind_step({s: r for s, r in m2x3.items() if f"M2x3_s{s}" not in refused}),
        "refused": refused,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="the unzipped kaggle_module_2x3_results folder")
    ap.add_argument("--out", default=None, help="write the summary JSON here (default: print it)")
    args = ap.parse_args(argv)
    text = json.dumps(analyze(args.root), indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
