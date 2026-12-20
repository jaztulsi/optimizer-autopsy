"""Second, separate scoring of prereg-v3, written from docs/prereg_v3.md at the tag (not from the scorer).

Shares no code with research/analysis/prereg_v3.py; standard library only. Also checks that the runs are clean.
    python rescore.py /path/to/ckpt/prereg_v3 [score.json]
"""

import itertools
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SHA = "1315095"  # the prereg-v3 tag
T7 = 2.4469  # t quantile, 0.975, 6 degrees of freedom: two-sided 95% interval = two one-sided tests at 0.025
SEEDS, STEPS = range(1, 8), (1000, 1800)
A0 = "--config results/mi300x_2026-10-27/t1_pilot/config.yaml --kind corrupt_batch"
CORE = "--taus 0 --c2-taus 0 --dts= --dose-taus 0 --placebo 8 --placebo-channels w"

bad = []  # every failed cleanliness check


def plan():
    """Folder name -> (inject step, horizons, the flags the frozen document gives)."""
    out = {}
    for s, i in itertools.product(SEEDS, STEPS):
        a = f"{A0} --seed {s} --inject-step {i}"
        out[f"s{s}_inj{i}"] = (i, "1,20,100,200", f"{a} --plant-coefs 1,10,30 {CORE}")
        out[f"s{s}_repair_inj{i}"] = (i, "1,20,100,200,999", f"{a} --battery repair --lag 3")
    e2 = (("0.95", 1980, "1,10,30", "1,10"), ("0.99", 1900, "1,22.4,67.1", "10,50"))
    e2 += (("0.999", 1000, "1,70.7,212", "100,500"), ("0.99", 1000, "1,22.4,67.1", "100,500"))
    for s in (1, 2, 3):
        for b2, i, c, h in e2:
            a = f"{A0} --seed {s} --betas 0.9,{b2} --inject-step {i}"
            out[f"s{s}_b2_{b2}_inj{i}"] = (i, h, f"{a} --plant-coefs {c} {CORE}")
        a = f"{A0} --seed {s} --betas 0.9,0.999 --inject-step 1000"
        out[f"s{s}_b2_0.999_repair"] = (1000, "100,500", f"{a} --battery repair --lag 3")
        for b1 in ("0.8", "0.95"):
            a = f"{A0} --seed {s} --betas {b1},0.95 --inject-step 1800"
            out[f"s{s}_b1_{b1}"] = (1800, "1,20,100", f"{a} --plant-coefs 1,10,30 {CORE}")
    return out


def pairs(argv):
    """['--a', '1', '--b=2'] -> {('a', '1'), ('b', '2')}"""
    got, i = set(), 0
    while i < len(argv):
        k, eq, v = argv[i].partition("=")
        if not eq:
            i, v = i + 1, argv[i + 1]
        got.add((k.lstrip("-"), v))
        i += 1
    return got


def load(name):
    files = list((ROOT / name).glob("*.json"))
    if len(files) != 1:
        bad.append(f"{name}: {len(files)} result files")
    return json.loads(files[0].read_text())


def check(name, r, inj, horizons, flags):
    s, arms = r["stamp"], r["branches"]
    if not s["git_sha"].startswith(SHA) or s["git_dirty"]:
        bad.append(f"{name}: code {s['git_sha'][:7]} dirty={s['git_dirty']}")
    got = {p for p in pairs(s["argv"][1:]) if p[0] not in ("data-dir", "out")}
    want = pairs(flags.split()) | {("horizons", horizons)}
    if got != want:
        bad.append(f"{name}: flags differ from the plan: {sorted(got ^ want)}")
    reads = {str(min(inj + int(h) - 1, 1999)) for h in horizons.split(",")} | {"1999"}  # no reading past the last step
    for a, b in arms.items():
        rewound = {str(inj)} if a.startswith("Brollback") else set()  # a rollback has no loss at the step it undoes
        if set(b["val"]) != reads - rewound:
            bad.append(f"{name} {a}: read at {sorted(b['val'])}, wanted {sorted(reads)}")
        if not all(math.isfinite(x) for x in [*b["val"].values(), *b["train_losses"]]):
            bad.append(f"{name} {a}: a loss is not finite")
        if b["survival"] != 1:
            bad.append(f"{name} {a}: did not survive")
        if b["horizon_shift"] == 0 and b["wasted_steps"] == 0 and len(b["train_losses"]) != 2000 - inj:
            bad.append(f"{name} {a}: {len(b['train_losses'])} steps, wanted {2000 - inj}")
    if "Pl_0" in arms and any(arms["Pl_0"][k] != arms["B*"][k] for k in ("val", "train_losses")):
        bad.append(f"{name}: the do-nothing copy differs from the clean run")
    if arms["B*"]["val"]["1999"] > 3.133:
        bad.append(f"{name}: clean run ended at {arms['B*']['val']['1999']:.3f}")


P = plan()
R = {n: load(n) for n in P}
for n, (inj, hor, flags) in P.items():
    check(n, R[n], inj, hor, flags)
for s, i in itertools.product(SEEDS, STEPS):
    for a in ("B*", "B0"):
        x, y = R[f"s{s}_inj{i}"]["branches"][a], R[f"s{s}_repair_inj{i}"]["branches"][a]
        if x["train_losses"] != y["train_losses"] or x["val"]["1999"] != y["val"]["1999"]:
            bad.append(f"s{s} step {i}: {a} differs between the dose file and the repair file")


def Y(name, arm, at="1999"):
    b = R[name]["branches"]
    return b[arm]["val"][at] - b["B*"]["val"][at]


def cell(name, c):
    """The 2 x 2 at one dose: (none, undo-v alone, E_m, pi)."""
    none, um, uv, umv = (Y(name, f"Px{c}{x}") for x in ("", "|U_m@0", "|U_v@0", "|U_mv@0"))
    e_m = uv - umv
    return none, uv, e_m, (-(none - uv - um + umv) / e_m if e_m > 0.002 else None)


def slope(hi, lo):
    return math.log(hi / lo) / math.log(3) if hi > 0 and lo > 0 else None


def flip_p(xs):
    """Exact one-sided sign-flip p: share of the 2^n sign patterns whose sum is at least the observed sum."""
    sums = [sum(abs(x) * g for x, g in zip(xs, gs)) for gs in itertools.product((1, -1), repeat=len(xs))]
    return sum(t >= sum(xs) - 1e-12 for t in sums) / len(sums)


def interval(xs):
    half = T7 * st.stdev(xs) / math.sqrt(len(xs))
    return st.mean(xs) - half, st.mean(xs) + half


D = {(s, i, c): cell(f"s{s}_inj{i}", c) for s in SEEDS for i in STEPS for c in (10, 30)}
per = {
    "P1": [st.mean(Y(f"s{s}_inj{i}", "B0") for i in STEPS) for s in SEEDS],
    "P5": [min(Y(f"s{s}_repair_inj{i}", "Bvreset") - Y(f"s{s}_repair_inj{i}", "B0") for i in STEPS) - 0.01 for s in SEEDS],
    "P2": [min(D[s, i, c][1] - D[s, i, c][0] for i in STEPS for c in (10, 30)) for s in SEEDS],
    "P3a": [min(D[s, i, 10][3] for i in STEPS) - 0.5 for s in SEEDS],
    "P3b": [min(D[s, i, 30][3] - D[s, i, 10][3] for i in STEPS) for s in SEEDS],
    "P4a": [st.mean(slope(D[s, i, 30][2], D[s, i, 10][2]) for i in STEPS) for s in SEEDS],
    "P4b": [1 - max(slope(D[s, i, 30][0], D[s, i, 10][0]) for i in STEPS) for s in SEEDS],
    "S3": [Y(f"s{s}_repair_inj1000", "Bspam_reset", "1998") - Y(f"s{s}_repair_inj1000", "Bspam_clip", "1998") for s in SEEDS],
}
limits = {"P1": (-0.01, 0.01), "P4a": (1.5, 2.5)}
out = {"per_seed": per, "result": {}}
for k, xs in per.items():
    if k in limits:
        lo, hi = interval(xs)
        out["result"][k] = {"mean": st.mean(xs), "interval": [lo, hi], "pass": limits[k][0] < lo and hi < limits[k][1]}
    else:
        out["result"][k] = {"mean": st.mean(xs), "p": flip_p(xs), "pass": sum(xs) > 0 and flip_p(xs) <= 0.025}

names = {"0.8": "_b1_0.8", "0.9": "_inj1800", "0.95": "_b1_0.95"}
out["S2 pi by beta1"] = {b: st.mean(cell(f"s{s}{n}", 10)[3] for s in (1, 2, 3)) for b, n in names.items()}

rows = {"0.95": (1980, (1, 10, 30)), "0.99": (1900, (1, 22.4, 67.1)), "0.999": (1000, (1, 70.7, 212))}
xb = {
    (b, c): [R[f"s{s}_b2_{b}_inj{i}"]["branches"][f"Px{c}"]["metrics"]["xbar"] for s in (1, 2, 3)]
    for b, (i, cs) in rows.items()
    for c in cs
}
ratio = [
    max(st.mean(u), st.mean(v)) / min(st.mean(u), st.mean(v))
    for (p, u), (q, v) in itertools.combinations(xb.items(), 2)
    if p[0] != q[0]
]
out["S1 matched"] = {
    f"b2={p[0]} c={p[1]} vs b2={q[0]} c={q[1]}": [max(a, b) / min(a, b) for a, b in zip(u, v)]
    for (p, u), (q, v) in itertools.combinations(xb.items(), 2)
    if p[0] != q[0] and max(st.mean(u), st.mean(v)) <= 2 * min(st.mean(u), st.mean(v))
}
out["S1"] = {"pairs": len(ratio), "matched": sum(x <= 2 for x in ratio), "closest_ratio": min(ratio)}
out["S1 mean dose"] = {f"b2={b} c={c}": st.mean(v) for (b, c), v in xb.items()}


def floor(name):
    pl = [Y(name, a) for a in R[name]["branches"] if a.startswith("Pl_w")]
    return {"sd": st.stdev(pl), "largest": max(map(abs, pl))}


out["floor"] = {n: floor(n) for n in P if any(a.startswith("Pl_w") for a in R[n]["branches"])}

# Every fix against doing nothing at the real spike: below zero = the fix helped. Descriptive, no claim.
arms = [a for a in R["s1_repair_inj1000"]["branches"] if a not in ("B*", "B0")]
out["fix minus nothing"] = {
    a: {i: [Y(f"s{s}_repair_inj{i}", a) - Y(f"s{s}_repair_inj{i}", "B0") for s in SEEDS] for i in STEPS} for a in arms
}
out["dirty"] = bad
Path(sys.argv[0]).with_suffix(".json").write_text(json.dumps(out, indent=1))

for k, v in out["result"].items():
    print(k, {a: (b if isinstance(b, bool) else json.loads(json.dumps(b), parse_float=lambda x: round(float(x), 5))) for a, b in v.items()})
for k in ("S2 pi by beta1", "S1", "S1 matched", "S1 mean dose"):
    print(k, out[k])
f = out["floor"]
print("floor: median sd", st.median(x["sd"] for x in f.values()), "| biggest wobble", max((x["largest"], n) for n, x in f.items()))
print("fix minus nothing, mean over 7 seeds (how many seeds it helped)")
for a, d in out["fix minus nothing"].items():
    print(f"  {a:14}", "  ".join(f"step {i}: {st.mean(x):+.4f} ({sum(v < 0 for v in x)}/7)" for i, x in d.items()))
print(f"checked {len(P)} folders, {len(bad)} problems")
for b in bad[:40]:
    print("  ", b)

if len(sys.argv) > 2:  # compare with the first scorer, whatever its layout: every per-seed value must appear in it
    seen = []

    def walk(o):
        for v in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
            walk(v)
        if isinstance(o, float):
            seen.append(o)

    walk(json.loads(Path(sys.argv[2]).read_text()))
    for k, xs in per.items():
        hit = sum(any(abs(x - y) < 1e-9 or abs(x + 0.01 - y) < 1e-9 for y in seen) for x in xs)
        print(f"{k}: {hit} of {len(xs)} per-seed values also in the first score")
