"""prereg-v3 scorer: per-seed statistics and the Family A / B verdicts of docs/prereg_v3.md (tag prereg-v3).

    python -m research.analysis.prereg_v3 results/exea_prereg_v3 --out results/exea_prereg_v3/score

Reads the instance dirs research/gpu/exea_prereg_v3.sh writes (s<k>_inj<step>, s<k>_repair_inj<step>,
s<k>_b1_<beta1>, s<k>_b2_<beta2>_*) and the runner's e1_seeds file (the cost rule), and writes score.json and
score.md. Written before any prereg-v3 data existed. CPU tests: research/tests/test_prereg_v3.py. Also scored, without
a pass or fail on the families: S1, S2, S3, v2's H-A..H-F on seeds 1-4, and v2's "within chaos" labels.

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
 R8 A diverged arm counts as the worst score (Jasraj, 18 Dec 2026, before any prereg-v3 data): its held-out loss at
    that probe is GUESS = ln(50304) = 10.8258 nats, the loss of equal logits over the model's vocabulary (vocab_size
    null in the proxy config, padded to 50304 in trunk.build_model_opt), and Y = GUESS - val(B*). Every such arm and
    probe is listed. A diverged placebo stays out of the floor (R13), a diverged Pl_0 still fails the Delta==0 check,
    and the arm's label stays "diverged". If B* itself diverges there is no Y: an E1 seed is excluded (R6), and in
    any other instance the values that need it are incomplete. A finite loss above GUESS is capped at GUESS and listed
    (accepted by Jasraj, 20 Dec 2026 UTC, before the results were opened). A non-survivor with a finite held-out loss
    keeps its measured value.
    What a stand-in may do, decided before the results were opened. Plain differences (P1, P2, P5, S3) use it: a fix
    that blows the model up counts as evidence of harm in P2 and P5, with the seeds and cells shown (Jasraj). Any pi,
    dose slope, or v2 share (H-C, H-E) or equality (H-D, H-F) with a stand-in input is undefined, so it counts against
    the claim, as R4 (Teacher's choice, at Jasraj's request).

Readings accepted by Jasraj, 20 Dec 2026 UTC, before the results were opened. R9-R16 are for the secondary analyses
(S1, S2 and v2's rules on seeds 1-4) and change no P or S3
result; only R16 touches S2. R17 changes a word in the primary table, never a pass:
 R9  "none" is the planted Px<c> at every dose, c = 1 included, for H-A..H-D and S1; it is B0, the real spike, for
     H-E and H-F (the repair battery has no planted doses).
 R10 H-A holds for a seed when d >= 2 at some c in both phases. c* is the smallest such c among 1, 10, 30.
 R11 H-A2 compares d, each beta1 arm with its own floor, as v2 wrote it. The order of the raw Y is shown beside it.
 R12 H-B..H-F hold for a seed only if every testable cell of both phases holds. A seed with no testable cell is "not
     testable" and does not count as holding. H-D has no pass: each seed reads global, selective or mixed. It skips
     cells with d < 2, as H-B and H-C do; v2's note scored H-D at every dose.
 R13 "Best RML arm" is the best of v2's three (RML@3, RML-cool@3, RML-sel@3), not RML-2. H-E needs both halves: RML
     closes >= 80% and the detector-timed skip closes <= 20%. Closing more than 100% counts as closing 80%; v2's note
     called such a pass "formal only", so the shares are printed. A repair battery has no placebos, so it uses the
     floor of the dose instance at the same seed and step. Placebos with a non-finite loss are left out of a floor, as
     in autopsy/report.py, and K is shown.
 R14 S1 checks all 3 x 3 dose pairs of every two beta2 values, one v-memory after the spike, and tests each pair whose
     x_bar is within a factor of 2 in every seed. "same row" marks the pairs the design meant to match. An undefined
     pi fails its pair (at c = 1 and step 1000, v2's E_m was below the 0.002 limit, so this can decide S1). S1 holds
     only if no tested pair fails and every two beta2 values have a tested pair; with a gap it is "partly testable".
     The table's ten-memory row is shown and not counted.
 R15 The labels cover every arm of every instance at the end of the run. An arm whose |d| >= 2 but |Y| < 0.01 is
     "below practical size".
 R16 A seed excluded from E1 is left out of "k of n" and named. A beta1 or beta2 instance whose own Pl_0 does not
     replay B* is read as missing in S1, S2 and H-A2, and named with the reason. Its labels are kept and marked.
 R17 Where the exact test cannot reach p < 0.025 whatever the data say (n <= 5 seeds, smallest p 1/2^n), the
     hypothesis is "incomplete", not "fail". An undefined value still fails it (R4). Its family stops either way.
 R18 A dose instance whose Pl_0 or B* has no value at some probe still counts, and is named as not fully checked.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os

import numpy as np

from research.analysis.stats import paired_bootstrap, sign_flip_p, tost
from research.autopsy.report import _sd

ALPHA = 0.025
STEPS = (1000, 1800)
HIGH = (10, 30)
CLEAN_MAX = 2.833 + 0.3  # seed 0's clean run + 0.3 nats (Rules, Exclusion)
GUESS = math.log(50304)  # held-out loss of a model that is only guessing (R8)
EM_MIN = 0.002  # pi is not computed at or below this E_m (Quantities)
S3_STEP = 1998  # horizon 999 of the fork from step 1000, before SPAM's reset at 1999
UNDEF = "undefined"  # counts against every hypothesis that uses it (R4)
D_MIN = 2  # v2: an effect below 2 sigma_chaos is "within chaos", and a spike below it is not testable
V2_SEEDS = (1, 2, 3, 4)
RML = ("RML@3", "RML-cool@3", "RML-sel@3")
E2 = {  # beta2 arms one v-memory after the spike: instance name, doses (exea_prereg_v3.sh)
    0.95: ("s{}_b2_0.95_inj1980", (1, 10, 30)),
    0.99: ("s{}_b2_0.99_inj1900", (1, 22.4, 67.1)),
    0.999: ("s{}_b2_0.999_inj1000", (1, 70.7, 212)),
}


class Worst(float):
    """The Y of an arm scored at the worst score (R8)."""


class Diverged(str):
    """In place of a Y whose clean run is not finite (R8): which fork."""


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


def _tag(fn, *xs):
    """_f for a difference: the result stays marked Worst if any input was, since arithmetic drops the mark."""
    out = _f(fn, *xs)
    return Worst(out) if isinstance(out, float) and any(isinstance(x, Worst) for x in xs) else out


def _r(fn, *xs):
    """_f for a ratio, share or equality: a stand-in input makes it undefined (R8)."""
    return _f((lambda *_: UNDEF) if any(isinstance(x, Worst) for x in xs) else fn, *xs)


def _fork_step(res):
    argv = res.get("stamp", {}).get("argv", [])
    return argv[argv.index("--inject-step") + 1] if "--inject-step" in argv else min(res["horizons"])


def _y(res, name, step=None):
    """val(name) - val(B*) at `step` (default: the last probe, R1). None if missing, Worst if the arm diverged, Diverged
    if B* did (R8)."""
    try:
        h = str(step if step is not None else max(res["horizons"]))
        val, clean = (res["branches"][n]["val"][h] for n in (name, "B*"))
        val - clean  # raises TypeError on a null value, so it reads as missing
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(clean):
        return Diverged(f"B* diverged (fork from step {_fork_step(res)})")
    return val - clean if val <= GUESS else Worst(GUESS - clean)  # NaN and inf compare False


def at_worst(runs: dict) -> dict:
    """{instance: {arm: {probe: held-out loss}}} of every value that is not finite or is above GUESS (R8), B* too."""
    out = {}
    for name, res in runs.items():
        for arm, br in res["branches"].items():
            bad = {h: str(v) for h, v in br.get("val", {}).items() if v is not None and not v <= GUESS}
            if bad:
                out.setdefault(name, {})[arm] = bad
    return out


def planted(res, c) -> dict:
    """{arm: Y} of one planted dose: none = Px<c>, then its three undo arms and the cooldown (R9)."""
    arms = {"none": "", "m": "|U_m@0", "v": "|U_v@0", "mv": "|U_mv@0", "cool": "|cool@0"}
    return {a: _y(res, f"Px{c:g}{tail}") for a, tail in arms.items()}


def cells(res) -> dict:
    """{c: {arm: Y}} for one dose instance (R2)."""
    out = {}
    for c in (1, *HIGH):
        y = planted(res, c)
        out[c] = y | {"none": _y(res, "B0") if c == 1 else y["none"], "Px": y["none"]}
    return out


def decompose(y: dict) -> dict:
    """D, E_m, E_v, I, pi and the total for one cell (prereg_v3.md, Quantities): Y(none) = D + E_m + E_v + I."""
    em = _tag(lambda v, mv: v - mv, y["v"], y["mv"])
    i = _tag(lambda n, v, m, mv: n - v - m + mv, y["none"], y["v"], y["m"], y["mv"])
    return {
        "D": y["mv"],
        "E_m": em,
        "E_v": _tag(lambda m, mv: m - mv, y["m"], y["mv"]),
        "I": i,
        "pi": _r(lambda i, e: -i / e if e > EM_MIN else UNDEF, i, em),
        "total": y["none"],
    }


def slope(q10, q30):
    """b(Q) = ln(Q(30) / Q(10)) / ln 3; undefined if either value is <= 0."""
    return _r(lambda a, b: math.log(b / a) / math.log(3) if a > 0 and b > 0 else UNDEF, q10, q30)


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
        # cells whose plain difference used a stand-in (R8): 4 for P2 (step x dose), 2 for P5 (step)
        "_stand_ins": {
            "P2": sum(any(isinstance(y[s][c][a], Worst) for a in ("v", "none")) for s in STEPS for c in HIGH),
            "P5": sum(any(isinstance(_y(rep.get(s), a), Worst) for a in ("Bvreset", "B0")) for s in STEPS),
        },
        "_cells": y,
        "_quantities": q,
    }


def _replay_fails(res):
    """Why Pl_0 (no nudge) is not B* at some probe, or None. A crashed fork's missing probes are not a failure."""
    d0 = [_y(res, "Pl_0", h) for h in res["horizons"]]
    bad = [d for d in d0 if d is not None and d != 0.0]
    if any(isinstance(d, Worst) for d in bad):
        return f"Pl_0 diverged (fork from step {_fork_step(res)}), so it does not replay B*"
    div = [str(d) for d in bad if isinstance(d, Diverged)]
    return div[0] if div else "Pl_0 does not replay B* exactly" if bad else None


def _replay_unchecked(res) -> bool:
    """Pl_0 or B* has no value at some probe, so the Delta==0 check is not complete (R18)."""
    return any(_y(res, "Pl_0", h) is None for h in res["horizons"])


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
        if _replay_fails(res):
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
    elif 0.5**x.size >= ALPHA:  # R17
        return row | {"result": "incomplete", "why": f"cannot be tested at n = {x.size}: smallest p is 1/{2**x.size}"}
    else:
        p = sign_flip_p(x)
    return row | {"p": p, "test": "t" if ttest else "sign-flip", "result": "pass" if p < ALPHA else "fail"}


def _both(*parts: dict) -> str:
    r = [p["result"] for p in parts]
    return "fail" if "fail" in r else "incomplete" if "incomplete" in r else "pass"


def floor(res) -> dict:
    """sigma_chaos: the SD of the w-channel placebos' Y at the end of the run, and how many are behind it (R13)."""
    ys = [_y(res, n) for n in (res or {}).get("branches", {}) if n.startswith("Pl_w#")]
    ys = [y for y in ys if isinstance(y, float) and not isinstance(y, Worst)]
    return {"sigma": _sd(ys), "k": len(ys)}


def _d(y, sigma):
    """An effect in chaos units, d = Y / sigma_chaos."""
    return _f(lambda a, s: a / s if s > 0 else UNDEF, y, sigma)


def _metric(res, arm, key):
    try:
        v = float(res["branches"][arm]["metrics"][key])
    except (KeyError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _when(d, ok, *xs, words=("holds", "fails"), f=_f):
    """One v2 cell: words[0] if ok(*xs), else words[1]; "not testable" where the spike's d is below 2."""
    if isinstance(d, float) and d < D_MIN:
        return "not testable"
    return f(lambda _, *x: words[0] if ok(*x) else words[1], d, *xs)


def _tally(words) -> str:
    """Several cells as one word (R12). "fails" wins, then a missing or diverged cell makes it incomplete."""
    left = set(words) - {"not testable"}
    if "fails" in left:
        return "fails"
    if left - {"holds", "global", "selective"}:
        return "incomplete"
    return "mixed" if len(left) > 1 else left.pop() if left else "not testable"


def v2_seed(e1: dict, rep: dict) -> dict:
    """v2's H-A..H-F for one seed: {hypothesis: {"result", "cells"}}. e1 / rep as in seed_stats."""
    cell = {h: {} for h in ("H-A", "H-B", "H-C", "H-D", "H-E", "H-F")}
    c_star, closes = {}, {}
    for s in STEPS:
        sig = floor(e1.get(s))["sigma"]
        ys = {c: planted(e1.get(s), c) for c in (1, *HIGH)}
        d = {c: _d(y["none"], sig) for c, y in ys.items()}
        c_star[s] = next((c for c, x in d.items() if isinstance(x, float) and x >= D_MIN), None)
        known = all(isinstance(x, float) for x in d.values())
        cell["H-A"][f"step {s}"] = "holds" if c_star[s] else "fails" if known else "incomplete"
        if c_star[s] and not all(isinstance(d[c], float) for c in d if c < c_star[s]):
            c_star[s] = None  # a lower dose has no value, so the smallest c is unknown
        for c, y in ys.items():
            at = f"step {s}, c = {c}"
            cell["H-B"][at] = _when(d[c], lambda v, n: v > n, y["v"], y["none"])
            cell["H-C"][at] = _when(d[c], lambda mv, n: 1 - mv / n >= 0.5, y["mv"], y["none"], f=_r)
            cell["H-D"][at] = _when(
                d[c], lambda k, n: abs(k - n) <= sig, y["cool"], y["none"], words=("global", "selective"), f=_r
            )
        r = rep.get(s)
        b0, at = _y(r, "B0"), f"step {s}"
        cl = {a: _r(lambda x, n: 1 - x / n if n else UNDEF, _y(r, a), b0) for a in (*RML, "Bskipstep_det")}
        cell["H-E"][at] = _when(_d(b0, sig), lambda *x: max(x[:-1]) >= 0.8 and x[-1] <= 0.2, *cl.values())
        sel = _y(r, "RML-sel@3"), _y(r, "RML@3"), _metric(r, "RML-sel@3", "v_edit_frac")
        cell["H-F"][at] = _when(_d(b0, sig), lambda a, b, f: abs(a - b) <= sig and f <= 0.02, *sel, f=_r)
        closes[s] = cl
    out = {h: {"result": _tally(w.values()), "cells": w} for h, w in cell.items()}
    out["H-A"]["c_star"], out["H-E"]["closes"] = c_star, closes
    return out


def h_a2(lo, hi) -> dict:
    """H-A2 for one seed: is d(c = 10) larger at beta1 = 0.95 (hi) than at 0.8 (lo)? Y's order is shown beside it."""
    y = [planted(r, 10)["none"] for r in (lo, hi)]
    sigma = [floor(r)["sigma"] for r in (lo, hi)]
    d = [_d(a, s) for a, s in zip(y, sigma)]
    word = [_f(lambda a, b: "holds" if b > a else "fails", *x) for x in (d, y)]
    return {"result": _tally(word[:1]), "d": d, "sigma": sigma, "Y": y, "Y_order": _tally(word[1:])}


def _s1_pair(a: dict, b: dict) -> dict:
    """S1 for one dose pair. a / b: {seed: (x_bar, pi)} of two beta2 arms, same seeds."""
    ratio = {k: _f(lambda p, q: max(p, q) / min(p, q) if min(p, q) > 0 else UNDEF, a[k][0], b[k][0]) for k in a}
    diff = {k: _f(lambda p, q: q - p, a[k][1], b[k][1]) for k in a}
    x = np.array([v for v in diff.values() if isinstance(v, float)])
    if any(isinstance(r, float) and r > 2 for r in ratio.values()):
        result = "not testable"
    elif not diff or not all(isinstance(r, float) for r in ratio.values()):
        result = "incomplete"
    elif any(v is None or isinstance(v, Diverged) for v in diff.values()):
        result = "incomplete"
    elif UNDEF in diff.values():
        result = "fails"
    else:
        result = "holds" if abs(x.mean()) < 0.15 else "fails"
    return {"result": result, "xbar_ratio": ratio, "pi_diff": diff} | _effect(x)


def s1(get, seeds) -> dict:
    """S1 (R14): does pi depend on beta2 at a matched dose? get: instance name -> result or None."""

    def arm(name, c):
        res = {k: get(name.format(k)) for k in seeds}
        return {k: (_metric(r, f"Px{c:g}", "xbar"), decompose(planted(r, c))["pi"]) for k, r in res.items()}

    arms = {b: [(c, arm(n, c)) for c in cs] for b, (n, cs) in E2.items()}
    pairs, covered = {}, []
    for b, b_ in itertools.combinations(arms, 2):
        got = {}
        for (i, (c, x)), (j, (c_, x_)) in itertools.product(enumerate(arms[b]), enumerate(arms[b_])):
            got[f"beta2 {b} c = {c:g} vs {b_} c = {c_:g}" + (" (same row)" if i == j else "")] = _s1_pair(x, x_)
        covered.append(any(p["result"] == "holds" for p in got.values()))
        pairs |= got
    words = [p["result"] for p in pairs.values()]
    result = _tally(words)
    if result == "holds" and not all(covered):
        result = "partly testable"
    ten = {}  # ten v-memories after the spike: shown, not counted (R14)
    for c, c_ in zip((1, *HIGH), (1, 22.4, 67.1)):
        ten[f"beta2 0.95 c = {c:g} vs 0.99 c = {c_:g}"] = _s1_pair(
            arm("s{}_inj1800", c), arm("s{}_b2_0.99_inj1000", c_)
        )
    tested = words.count("holds") + words.count("fails")
    return {"result": result, "tested": tested, "pairs": pairs, "ten_memories": ten}


def labels(runs: dict) -> dict:
    """v2's labels (R15): every arm of every instance as within chaos, below practical size or practical size."""

    def label(y, d):
        if isinstance(y, Worst) or not isinstance(y, float):
            return "missing" if y is None else "diverged"
        if not isinstance(d, float):
            return "no floor"
        return "within chaos" if abs(d) < D_MIN else "below practical size" if abs(y) < 0.01 else "practical size"

    out = {}
    for name, res in runs.items():
        arms = [n for n in res["branches"] if n != "B*" and not n.startswith("Pl_")]
        if not arms:  # a chaos battery: placebos only
            continue
        src = name.replace("_repair_inj", "_inj").replace("_b2_0.999_repair", "_b2_0.999_inj1000")
        fl = floor(runs.get(src))  # a repair battery has no placebos: the same trunk and step's dose instance has
        ys = {n: _y(res, n) for n in arms}
        ds = {n: _d(y, fl["sigma"]) for n, y in ys.items()}
        rows = {n: {"Y": ys[n], "d": ds[n], "label": label(ys[n], ds[n])} for n in arms}
        out[name] = fl | {"floor_from": src, "arms": rows}
    return out


def _dead(res) -> list:
    """Branches that did not survive (mve writes survival = 0); reported, never dropped (v2's rule)."""
    return [n for n, b in res["branches"].items() if b.get("survival", 1) == 0]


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
        row = verdict({k: s[h] for k, s in stats.items()}, test, ttest and test == "positive")
        if h in ("P2", "P5"):
            used = [s["_stand_ins"][h] for s in stats.values()]
            row["stand_ins"] = {"seeds": sum(n > 0 for n in used), "cells": sum(used)}
        return row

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

    dropped = {}  # secondary instances that fail their own Delta==0 check, with the reason (R16)

    def own(name):
        res = runs.get(name)
        why = _replay_fails(res) if res is not None else None
        if why:
            dropped[name] = why
            return None
        return res

    s2 = {}  # beta1 order of the seed-mean pi(c = 10, step 1800), seeds 1-3, two-sided and descriptive
    for b1, name in ((0.8, "s{}_b1_0.8"), (0.9, "s{}_inj1800"), (0.95, "s{}_b1_0.95")):
        p = {k: decompose(cells(own(name.format(k)))[10])["pi"] for k in (1, 2, 3) if k not in excluded}
        x = [v for v in p.values() if isinstance(v, float)]
        s2[b1] = {"per_seed": p, "mean": sum(x) / len(x) if x else None, "n": len(x)}
    ranked = [b for b in s2 if s2[b]["mean"] is not None]
    shared = [k for k in (1, 2, 3) if all(isinstance(v["per_seed"].get(k), float) for v in s2.values())]
    shared_order = sorted(s2, key=lambda b: sum(s2[b]["per_seed"][k] for k in shared)) if shared else []
    s3 = {}  # SPAM's reset vs its clip at step 1000, c = 1, read at step 1998; the p carries no claim
    for k in stats:
        rep = runs.get(f"s{k}_repair_inj1000")
        s3[k] = _f(lambda r, c: r - c, _y(rep, "Bspam_reset", S3_STEP), _y(rep, "Bspam_clip", S3_STEP))
    x3 = np.array([v for v in s3.values() if isinstance(v, float)])
    p3 = sign_flip_p(x3) if x3.size and x3.size == len(s3) else None
    s1_ = s1(own, [k for k in (1, 2, 3) if k not in excluded])
    v2 = {}  # {hypothesis: {seed: {"result", "cells"}}}
    for k in V2_SEEDS:
        if k in stats:
            rep = {s: runs.get(f"s{k}_repair_inj{s}") for s in STEPS}
            for h, r in v2_seed({s: runs.get(f"s{k}_inj{s}") for s in STEPS}, rep).items():
                v2.setdefault(h, {})[k] = r
            if k <= 3:  # the beta1 arms run on seeds 1-3
                v2.setdefault("H-A2", {})[k] = h_a2(own(f"s{k}_b1_0.8"), own(f"s{k}_b1_0.95"))
    lab = labels(runs)
    for n, r in lab.items():  # kept, and marked if the seed is excluded or the instance (or its floor's) is dropped
        why = excluded.get(int(n[1:].split("_")[0]))
        r["note"] = f"seed excluded: {why}" if why else dropped.get(r["floor_from"], "")
    return {
        "n_seeds": n_seeds,
        "test": "one-sided t (cost rule)" if ttest else "exact sign-flip",
        "excluded": excluded,
        "families": families,
        "S2": {
            "by_beta1": s2,
            "beta1_by_mean_pi": sorted(ranked, key=lambda b: s2[b]["mean"]),
            "shared_seeds": shared,
            "beta1_on_shared_seeds": shared_order,
        },
        "S3": {"per_seed": s3, **_effect(x3), "sign_flip_p": p3},
        "S1": s1_,
        "V2": dict(sorted(v2.items())),
        "labels": lab,
        "non_survivors": {n: a for n, r in runs.items() if (a := _dead(r))},
        "dropped": dropped,
        "at_worst": at_worst(runs),
        "unchecked": [n for n, r in runs.items() if "_repair" not in n and _replay_unchecked(r)],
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
        f"Excluded: {sc['excluded'] or 'none'}. Readings R1-R18: research/analysis/prereg_v3.py.",
    ]
    seeds = list(sc["per_seed"])
    for fam, hyps in sc["families"].items():
        lines += ["", f"## Family {fam}", "", "| ID | Result | Part | Mean | 95% bootstrap | t interval or p | Note |"]
        lines.append("|---|---|---|---|---|---|---|")
        for h, r in hyps.items():
            for n, p in r["parts"].items():
                cols = [h, r["result"], f"{n}: {p.get('result', '-')}", _num(p.get("mean")), p.get("boot95", "-")]
                note = p.get("why", r.get("why", ""))
                if "stand_ins" in p:
                    si = p["stand_ins"]
                    note = f"{note} stand-ins: {si['seeds']} seeds, {si['cells']} cells".strip()
                cols += [p.get("t95", p.get("p", "-")), note]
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
        f"seeds behind each mean {({b: v['n'] for b, v in s2['by_beta1'].items()})}). "
        f"On the seeds all three share, {s2['shared_seeds']}: {s2['beta1_on_shared_seeds']}",
        f"- S3, Y(Bspam_reset) - Y(Bspam_clip) at step {S3_STEP}: mean {_num(s3.get('mean'))}, 95% bootstrap "
        f"{s3.get('boot95', '-')}, sign-flip p {s3['sign_flip_p']} (no claim); per seed {s3['per_seed']}",
        "",
        f"## S1: {sc['S1']['result']} ({sc['S1']['tested']} of {len(sc['S1']['pairs'])} pairs tested)",
        "",
        "Holds if the seed-mean pi differs by less than 0.15 at a matched x_bar (within a factor of 2, every seed) "
        "and every two beta2 values have a tested pair.",
        "",
        "| Pair | Result | Mean pi difference | 95% bootstrap | x_bar ratio per seed | pi difference per seed |",
        "|---|---|---|---|---|---|",
    ]
    s1_rows = list(sc["S1"]["pairs"].items())
    s1_rows += [(f"{n} (ten memories, not counted)", p) for n, p in sc["S1"]["ten_memories"].items()]
    for n, p in s1_rows:
        cols = [n, p["result"], _num(p.get("mean")), p.get("boot95", "-"), p["xbar_ratio"], p["pi_diff"]]
        lines.append("| " + " | ".join(map(_cell, cols)) + " |")
    lines += ["", "## v2's hypotheses, seeds 1-4", "", "| ID | Summary | Per seed |", "|---|---|---|"]
    for h, by in sc["V2"].items():
        words = [r["result"] for r in by.values()]
        if h == "H-D":
            tally = ", ".join(f"{w} in {words.count(w)}" for w in dict.fromkeys(words)) + f" of {len(words)} seeds"
        else:
            tally = f"holds in {words.count('holds')} of {len(words)} seeds"
        extra = {"H-A": ["c_star"], "H-A2": ["d", "sigma", "Y_order"], "H-E": ["closes"]}.get(h, [])
        each = [", ".join([f"s{k}: {r['result']}"] + [f"{x} {r[x]}" for x in extra]) for k, r in by.items()]
        lines.append("| " + " | ".join(map(_cell, (h, tally, "; ".join(each)))) + " |")
    lines += [
        "",
        "## v2's labels, end of the run",
        "",
        'An arm "within chaos" (|d| < 2) is never interpreted. Values are in score.json.',
        "",
        "| Instance | sigma_chaos (K, from) | Practical size | Below practical size | Within chaos | Other |",
        "|---|---|---|---|---|---|",
    ]
    for n, r in sc["labels"].items():
        by = {}
        for a, x in r["arms"].items():
            by.setdefault(x["label"], []).append(a)
        cols = [n + (f" ({r['note']})" if r["note"] else ""), f"{r['sigma']} (K = {r['k']}, {r['floor_from']})"]
        cols += [", ".join(by.pop(w, [])) or "-" for w in ("practical size", "below practical size", "within chaos")]
        cols.append("; ".join(f"{w}: {', '.join(a)}" for w, a in by.items()) or "-")
        lines.append("| " + " | ".join(map(_cell, cols)) + " |")
    lines += [
        "",
        f"- Non-survivors: {sc['non_survivors'] or 'none'}",
        f"- Instances read as missing (R16): {sc['dropped'] or 'none'}",
        f"- Scored as the worst score, {GUESS:.4f} nats (R8), by arm and probe: {sc['at_worst'] or 'none'}",
        f"- Instances with no Pl_0, or a probe without a value, so Delta==0 is not fully checked (R18): "
        f"{sc['unchecked'] or 'none'}",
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
