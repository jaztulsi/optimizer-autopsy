"""prereg-v3 scorer: per-seed statistics and the Family A / B verdicts of docs/prereg_v3.md (tag prereg-v3).

    python -m research.analysis.prereg_v3 results/exea_prereg_v3 --out results/exea_prereg_v3/score

Reads the instance dirs research/gpu/exea_prereg_v3.sh writes (s<k>_inj<step>, s<k>_repair_inj<step>,
s<k>_b1_<beta1>) and the runner's e1_seeds file (the cost rule), and writes score.json and score.md. Written
before any prereg-v3 data existed. CPU tests: research/tests/test_prereg_v3.py. Not scored here: S1 (beta2 arms,
x_bar matching), v2's H-A..H-F on seeds 1-4, and the "within chaos" label (|d| < 2; autopsy/report.py).

Readings where the frozen text leaves a choice (the results note lists them as written here):
 R1 Y(arm) = val(arm) - val(B*) at the fork's last probe, step max_steps - 1 = 1999 ("the end of the run").
 R2 E1 at c = 10, 30: none = Px<c>; undo-m, undo-v, undo-m+v = Px<c>|U_m@0, |U_v@0, |U_mv@0 (cooldown,
    |cool@0, is shown only). At c = 1, none = B0, the real spike; Px1 is shown beside it.
 R3 P5 takes Bvreset and B0 from the remedy battery of the same seed and step.
 R4 A seed that "counts against" a hypothesis (pi or a slope undefined) fails it outright, as if its statistic
    were -inf: the hypothesis is reported as failing, with the seeds named.
 R5 P4(a)'s 95% interval is the t interval, the bounds of two one-sided t-tests at alpha = 0.025, as in P1.
 R6 A seed's Delta==0 gate is its E1 Pl_0 fork replaying B* exactly at every probe; its clean run is B* at
    step 1999. Either failing excludes the seed; a non-finite value fails either check.
 R7 e1_seeds = 5 (cost rule) switches P2, P3, P4(b) and P5 to the one-sided t-test of mean > 0.
 R8 An arm that ran but has a non-finite held-out loss is reported as diverged, with the arm and seeds named. Its
    hypothesis is incomplete: no number stands in for it in a test.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from research.analysis.stats import paired_bootstrap, sign_flip_p, tost

ALPHA = 0.025
STEPS = (1000, 1800)
HIGH = (10, 30)
CLEAN_MAX = 2.833 + 0.3  # seed 0's clean run + 0.3 nats (Rules, Exclusion)
EM_MIN = 0.002  # pi is not computed at or below this E_m (Quantities)
S3_STEP = 1998  # horizon 999 of the fork from step 1000, before SPAM's reset at 1999
UNDEF = "undefined"  # counts against every hypothesis that uses it (R4)


class Diverged(str):
    """In place of a Y whose arm ran but is not finite (R8): which arm, in which fork."""


def _f(fn, *xs):
    """fn(*xs); Diverged if any input diverged, else None if any is missing, else UNDEF if any is undefined."""
    div = [part for x in xs if isinstance(x, Diverged) for part in x.split(", ")]
    if div:
        return Diverged(", ".join(dict.fromkeys(div)))
    if any(x is None for x in xs):
        return None
    if any(isinstance(x, str) for x in xs):
        return UNDEF
    return fn(*xs)


def _y(res, name, step=None):
    """val(name) - val(B*) at `step` (default: the last probe, R1); None if missing, Diverged if not finite (R8)."""
    try:
        h = str(step if step is not None else max(res["horizons"]))
        val, clean = (res["branches"][n]["val"][h] for n in (name, "B*"))
        y = val - clean
    except (KeyError, TypeError, ValueError):
        return None
    if math.isfinite(y):
        return y
    # the first horizon is 1 in every run scored here, so the first probe is the fork's own step
    return Diverged(f"{name if math.isfinite(clean) else 'B*'} diverged (fork from step {min(res['horizons'])})")


def cells(res) -> dict:
    """{c: {arm: Y}} for one dose instance (R2)."""
    out = {}
    for c in (1, *HIGH):
        p = f"Px{c}"
        out[c] = {"none": _y(res, "B0" if c == 1 else p), "Px": _y(res, p)}
        out[c] |= {a: _y(res, f"{p}|U_{a}@0") for a in ("m", "v", "mv")} | {"cool": _y(res, f"{p}|cool@0")}
    return out


def decompose(y: dict) -> dict:
    """D, E_m, E_v, I, pi and the total for one cell (prereg_v3.md, Quantities): Y(none) = D + E_m + E_v + I."""
    em = _f(lambda v, mv: v - mv, y["v"], y["mv"])
    i = _f(lambda n, v, m, mv: n - v - m + mv, y["none"], y["v"], y["m"], y["mv"])
    return {
        "D": y["mv"],
        "E_m": em,
        "E_v": _f(lambda m, mv: m - mv, y["m"], y["mv"]),
        "I": i,
        "pi": _f(lambda i, e: -i / e if e > EM_MIN else UNDEF, i, em),
        "total": y["none"],
    }


def slope(q10, q30):
    """b(Q) = ln(Q(30) / Q(10)) / ln 3; undefined if either value is <= 0."""
    return _f(lambda a, b: math.log(b / a) / math.log(3) if a > 0 and b > 0 else UNDEF, q10, q30)


def seed_stats(e1: dict, rep: dict) -> dict:
    """Every primary per-seed statistic for one seed. e1 / rep: {step: instance result or None}."""
    y = {s: cells(e1.get(s)) for s in STEPS}
    q = {s: {c: decompose(y[s][c]) for c in HIGH} for s in STEPS}
    pi = {s: {c: q[s][c]["pi"] for c in HIGH} for s in STEPS}
    return {
        "P1": _f(lambda a, b: (a + b) / 2, *(y[s][1]["none"] for s in STEPS)),
        "P5": _f(
            lambda *d: min(d),
            *(_f(lambda r, n: r - n - 0.01, _y(rep.get(s), "Bvreset"), _y(rep.get(s), "B0")) for s in STEPS),
        ),
        "P2": _f(
            lambda *d: min(d), *(_f(lambda v, n: v - n, y[s][c]["v"], y[s][c]["none"]) for s in STEPS for c in HIGH)
        ),
        "P3a": _f(lambda *d: min(d), *(_f(lambda p: p - 0.5, pi[s][10]) for s in STEPS)),
        "P3b": _f(lambda *d: min(d), *(_f(lambda a, b: b - a, pi[s][10], pi[s][30]) for s in STEPS)),
        "P4a": _f(lambda *b: sum(b) / len(b), *(slope(q[s][10]["E_m"], q[s][30]["E_m"]) for s in STEPS)),
        "P4b": _f(lambda *b: 1 - max(b), *(slope(q[s][10]["total"], q[s][30]["total"]) for s in STEPS)),
        "_cells": y,
        "_quantities": q,
    }


def exclusion(e1: dict):
    """Why a seed is excluded (R6), or None."""
    for s, res in e1.items():
        if res is None:
            continue
        hs = res["horizons"]
        bstar = res["branches"].get("B*", {}).get("val", {}).get(str(max(hs)))
        if bstar is not None and not math.isfinite(bstar):  # before the gate: Pl_0 - B* is nan here too
            return f"clean run diverged: held-out loss {bstar} at step {max(hs)}"
        if bstar is not None and bstar > CLEAN_MAX:
            return f"clean run ends at {bstar:.4f} nats, above {CLEAN_MAX:.3f}"
        d0 = [_y(res, "Pl_0", h) for h in hs]  # None where a crashed fork never reached h: not a failure
        if any(d is not None and d != 0.0 for d in d0):
            return f"Pl_0 does not replay B* exactly in the fork from step {s} (Delta==0 gate)"
    return None


def _effect(x: np.ndarray) -> dict:
    out = {"mean": float(x.mean())} if x.size else {}
    if x.size >= 2:
        b = paired_bootstrap(x, np.zeros_like(x))
        out["boot95"] = [b["lo"], b["hi"]]
    return out


def verdict(vals: dict, test: str, ttest: bool) -> dict:
    """One hypothesis part. test: "positive" (mean > 0), "equiv" (P1, +-0.01) or "interval" (P4a, [1.5, 2.5])."""
    missing = [k for k, v in vals.items() if v is None]
    div = [f"seed {k}: {v}" for k, v in vals.items() if isinstance(v, Diverged)]
    undef = [k for k, v in vals.items() if isinstance(v, str) and not isinstance(v, Diverged)]
    x = np.array([v for v in vals.values() if isinstance(v, float)], dtype=np.float64)
    row = {"per_seed": vals, "n": len(vals)} | _effect(x)
    if missing or div:
        why = div + ([f"no value for seeds {missing}"] if missing else [])
        return row | {"result": "incomplete", "why": "; ".join(why)}
    if undef:
        return row | {"result": "fail", "why": f"seeds {undef} count against it (R4)"}
    if x.size < 2:
        return row | {"result": "incomplete", "why": "fewer than 2 seeds"}
    if test == "equiv":
        t = tost(x, np.zeros_like(x), margin=0.01, alpha=ALPHA)
        return row | {"t95": [t["lo"], t["hi"]], "result": "pass" if t["equivalent"] else "fail"}
    if test == "interval":
        t = tost(x - 2.0, np.zeros_like(x), margin=0.5, alpha=ALPHA)
        return row | {"t95": [t["lo"] + 2.0, t["hi"] + 2.0], "result": "pass" if t["equivalent"] else "fail"}
    if ttest:
        from scipy.stats import ttest_1samp

        p = float(ttest_1samp(x, 0.0, alternative="greater").pvalue)
    else:
        p = sign_flip_p(x)
    return row | {"p": p, "test": "t" if ttest else "sign-flip", "result": "pass" if p < ALPHA else "fail"}


def _both(*parts: dict) -> str:
    r = [p["result"] for p in parts]
    return "fail" if "fail" in r else "incomplete" if "incomplete" in r else "pass"


def score(runs: dict, n_seeds: int) -> dict:
    """runs: {runner instance name: mve result}. n_seeds: 7, or 5 under the cost rule (R7)."""
    ttest = n_seeds == 5
    stats, excluded = {}, {}
    for k in range(1, n_seeds + 1):
        e1 = {s: runs.get(f"s{k}_inj{s}") for s in STEPS}
        why = exclusion(e1)
        if why:
            excluded[k] = why
        else:
            stats[k] = seed_stats(e1, {s: runs.get(f"s{k}_repair_inj{s}") for s in STEPS})

    def part(h, test):
        return verdict({k: s[h] for k, s in stats.items()}, test, ttest and test == "positive")

    rows = {
        "A": [("P1", {"P1": part("P1", "equiv")}), ("P5", {"P5": part("P5", "positive")})],
        "B": [
            ("P2", {"P2": part("P2", "positive")}),
            ("P3", {"P3a": part("P3a", "positive"), "P3b": part("P3b", "positive")}),
            ("P4", {"P4a": part("P4a", "interval"), "P4b": part("P4b", "positive")}),
        ],
    }
    families = {}
    for fam, hyps in rows.items():
        stop, out = None, {}
        for h, parts in hyps:
            if stop:  # fixed order: everything after the first non-pass is "not tested" (Hypotheses)
                hidden = ("p", "t95", "test", "result", "why")
                parts = {n: {k: v for k, v in p.items() if k not in hidden} for n, p in parts.items()}
                out[h] = {"result": "not tested", "why": f"{stop} did not pass", "parts": parts}
                continue
            out[h] = {"result": _both(*parts.values()), "parts": parts}
            if out[h]["result"] != "pass":
                stop = h
        families[fam] = out

    s2 = {}  # beta1 order of the seed-mean pi(c = 10, step 1800), seeds 1-3, two-sided and descriptive
    for b1, name in ((0.8, "s{}_b1_0.8"), (0.9, "s{}_inj1800"), (0.95, "s{}_b1_0.95")):
        p = {k: decompose(cells(runs.get(name.format(k)))[10])["pi"] for k in (1, 2, 3) if k not in excluded}
        x = [v for v in p.values() if isinstance(v, float)]
        s2[b1] = {"per_seed": p, "mean": sum(x) / len(x) if x else None, "n": len(x)}
    ranked = [b for b in s2 if s2[b]["mean"] is not None]
    s3 = {}  # SPAM's reset vs its clip at step 1000, c = 1, read at step 1998; the p carries no claim
    for k in stats:
        rep = runs.get(f"s{k}_repair_inj1000")
        s3[k] = _f(lambda r, c: r - c, _y(rep, "Bspam_reset", S3_STEP), _y(rep, "Bspam_clip", S3_STEP))
    x3 = np.array([v for v in s3.values() if isinstance(v, float)])
    p3 = sign_flip_p(x3) if x3.size and x3.size == len(s3) else None
    return {
        "n_seeds": n_seeds,
        "test": "one-sided t (cost rule)" if ttest else "exact sign-flip",
        "excluded": excluded,
        "families": families,
        "S2": {"by_beta1": s2, "beta1_by_mean_pi": sorted(ranked, key=lambda b: s2[b]["mean"])},
        "S3": {"per_seed": s3, **_effect(x3), "sign_flip_p": p3},
        "per_seed": {k: {"cells": s["_cells"], "quantities": s["_quantities"]} for k, s in stats.items()},
    }


def load(root: str) -> dict:
    """{instance dir name: mve result} for every s* instance dir under root."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "s*"))):
        for f in glob.glob(os.path.join(d, "*.json")):
            res = json.load(open(f))
            if "branches" in res:
                runs[os.path.basename(d)] = res
    return runs


def _num(v):
    return f"{v:+.5f}" if isinstance(v, float) else _cell(v)


def _cell(v):
    return str(v).replace("|", "\\|")  # arm names such as Px30|U_v@0 would split a markdown table cell


def markdown(sc: dict) -> str:
    lines = [
        "# prereg-v3 score (docs/prereg_v3.md, tag prereg-v3)",
        "",
        f"Seeds 1-{sc['n_seeds']}, {sc['test']} test at one-sided alpha = {ALPHA}. "
        f"Excluded: {sc['excluded'] or 'none'}. Readings R1-R8: research/analysis/prereg_v3.py.",
    ]
    seeds = list(sc["per_seed"])
    for fam, hyps in sc["families"].items():
        lines += ["", f"## Family {fam}", "", "| ID | Result | Part | Mean | 95% bootstrap | t interval or p | Note |"]
        lines.append("|---|---|---|---|---|---|---|")
        for h, r in hyps.items():
            for n, p in r["parts"].items():
                cols = [h, r["result"], f"{n}: {p.get('result', '-')}", _num(p.get("mean")), p.get("boot95", "-")]
                cols += [p.get("t95", p.get("p", "-")), p.get("why", r.get("why", ""))]
                lines.append("| " + " | ".join(map(_cell, cols)) + " |")
        lines += ["", "| Part | " + " | ".join(f"s{k}" for k in seeds) + " |", "|---" * (len(seeds) + 1) + "|"]
        for h, r in hyps.items():
            for n, p in r["parts"].items():
                lines.append(f"| {n} | " + " | ".join(_num(v) for v in p["per_seed"].values()) + " |")
        if fam == "A":  # the planted c = 1 arm beside the real spike (Hypotheses, Family A); not tested
            for s in STEPS:
                for arm, key in (("B0", "none"), ("Px1", "Px")):
                    ys = [sc["per_seed"][k]["cells"][s][1][key] for k in seeds]
                    lines.append(f"| {arm}, c = 1, step {s} | " + " | ".join(map(_num, ys)) + " |")
    s2, s3 = sc["S2"], sc["S3"]
    lines += [
        "",
        "## Secondary (no pass/fail)",
        "",
        f"- S2, beta1 order of the seed-mean pi(c = 10, step 1800), low to high: {s2['beta1_by_mean_pi']} "
        f"(means {({b: v['mean'] for b, v in s2['by_beta1'].items()})}; "
        f"seeds behind each mean {({b: v['n'] for b, v in s2['by_beta1'].items()})})",
        f"- S3, Y(Bspam_reset) - Y(Bspam_clip) at step {S3_STEP}: mean {_num(s3.get('mean'))}, 95% bootstrap "
        f"{s3.get('boot95', '-')}, sign-flip p {s3['sign_flip_p']} (no claim); per seed {s3['per_seed']}",
        "- Not scored here: S1, v2's H-A..H-F on seeds 1-4, and the |d| < 2 chaos label (autopsy/report.py).",
    ]
    return "\n".join(lines) + "\n"


def main(root: str, out: str) -> dict:
    path = os.path.join(root, "e1_seeds")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: the cost rule has not been decided, so there is nothing to score")
    sc = score(load(root), int(open(path).read().strip()))
    os.makedirs(out, exist_ok=True)
    json.dump(sc, open(os.path.join(out, "score.json"), "w"), indent=1, default=str)
    md = markdown(sc)
    open(os.path.join(out, "score.md"), "w").write(md)
    print(md)
    return sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="the runner's output dir (results/exea_prereg_v3)")
    ap.add_argument("--out", help="where score.json / score.md go (default: <root>/score)")
    a = ap.parse_args()
    main(a.root, a.out or os.path.join(a.root, "score"))
