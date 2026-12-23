"""Paper figures (PDF) and LaTeX tables, built only from committed results. Zero GPU.

    python -m research.analysis.figures --out docs/paper

writes figures/fig{1..4}_*.pdf and tables/table{1a,1b,2,3,4}_*.tex under --out. Every table carries `% source:` lines
and every figure a source footer naming the result files its numbers come from. CUDA (Kaggle T4) and MI300X results
are never pooled: they sit in separate panels and separate tables.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from pathlib import Path

from matplotlib.figure import Figure  # ponytail: OO API, no pyplot, so no backend to pick

from research.analysis import prereg_v3 as pv
from research.autopsy import analyze_module2x3 as an
from research.theory import coarse_dose_kernel as cdk

ROOT = Path(__file__).resolve().parents[2]
CUDA_11M = "results/kaggle_11m_2026-12-21/kaggle_11m_results"
MI_V3 = "results/mi300x_2026-12-19/prereg_v3"
MI_PAIRED = "results/mi300x_2026-12-19/extra/paired_shrink*/paired_shrink.json"
M2X3 = "results/kaggle_module_2x3_2026-12-22"
SEEDS = range(1, 8)
STEPS = (1000, 1800)
# (label, CUDA A2 arm, MI300X arm); damage = val(arm) - val(B*) at step 1999, in nats
ARMS = [
    ("no repair", "Px30", "Px30"),
    ("undo v", "Px30|U_v@0", "Px30|U_v@0"),
    ("Paired Shrink", "Px30|Paired@0", "Px30|paired"),
    ("undo m+v", "Px30|U_mv@0", "Px30|U_mv@0"),
]
BASELINES = [("no repair", "Px30"), ("ZClip", "Px30|Bzclip"), ("SPAM", "Px30|Bspam"),
             ("Paired Shrink", "Px30|Paired@0"), ("undo m+v", "Px30|U_mv@0")]
A1_ARMS = [("no repair (B0)", "B0"), ("ZClip", "Bzclip"), ("SPAM", "Bspam"), ("reset v", "Bvreset"),
           ("RML@3", "RML@3"), ("Paired Shrink", "Paired@0")]
COLORS = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#CCB974", "#64B5CD"]


def _one(pattern: str) -> dict:
    files = glob.glob(str(ROOT / pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"{pattern}: expected one file, found {len(files)}")
    return json.load(open(files[0]))


def _dmg(res, arm) -> float:
    y = pv._y(res, arm)  # val(arm) - val(B*) at the last horizon (1999 for A2 and prereg-v3)
    if not isinstance(y, float):
        raise ValueError(f"{arm}: {y!r}")
    return y


def cuda_a2() -> dict:
    """{(label, step): [damage per seed]} from the Kaggle T4 A2 runs."""
    out = {}
    for step in STEPS:
        runs = [_one(f"{CUDA_11M}/A2_inj{step}_s{k}/*_repair.json") for k in SEEDS]
        for label, arm in {(a[0], a[1]) for a in ARMS} | set(BASELINES):
            out[label, step] = [_dmg(r, arm) for r in runs]
    return out


def cuda_a1() -> dict:
    """{(label, regime): [damage per seed]} from the Kaggle T4 A1 runs (5 seeds, last horizon = step 1199)."""
    out = {}
    for regime in ("clipoff", "surge3"):
        runs = [_one(f"{CUDA_11M}/A1_{regime}_s{k}/*_repair.json") for k in range(1, 6)]
        for label, arm in A1_ARMS:
            out[label, regime] = [_dmg(r, arm) for r in runs]
    return out


def mi300x() -> dict:
    """{(label, step): [damage per seed]}: none / undo v / undo m+v from prereg-v3 core runs (7 seeds); Paired Shrink
    from the extra paired_shrink runs (the seeds that ran it)."""
    runs = pv.load(str(ROOT / MI_V3))
    out = {}
    for step in STEPS:
        for label, _, arm in ARMS:
            if label != "Paired Shrink":
                out[label, step] = [_dmg(runs[f"s{k}_inj{step}"], arm) for k in SEEDS]
    inst = {}
    for f in sorted(glob.glob(str(ROOT / MI_PAIRED))):
        inst |= json.load(open(f))["instances"]
    # seeds that ran both spike steps; seed 7 ran step 1000 only before the box ended, so it is no full seed
    both = set.intersection(*({k.split("_")[0] for k in inst if k.endswith(f"_inj{s}")} for s in STEPS))
    for step in STEPS:
        out["Paired Shrink", step] = [inst[f"{s}_inj{step}"]["Px30|paired"]["damage"]["1999"] for s in sorted(both)]
    return out


def _ms(x) -> str:
    sd = statistics.stdev(x) if len(x) > 1 else float("nan")
    return f"{statistics.fmean(x):.4f} $\\pm$ {sd:.4f} ({len(x)})"


def _tex(path: Path, sources: list[str], caption: str, label: str, head: list[str], rows: list[list[str]]):
    lines = [f"% source: {s}" for s in sources] + ["% built by research/analysis/figures.py; do not edit by hand"]
    lines += ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              "\\begin{tabular}{l" + "r" * (len(head) - 1) + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def _save(fig, path: Path, sources: list[str]):
    fig.text(0.01, 0.005, "source: " + "; ".join(sources), fontsize=5, color="0.4", ha="left", va="bottom")
    fig.savefig(path, metadata={"CreationDate": None})  # no timestamp, so a rebuild is byte-stable


def fig1(cuda, mi, path):
    fig = Figure(figsize=(8, 3.2))
    for i, (data, title) in enumerate([(cuda, "CUDA (Kaggle T4), 7 seeds"), (mi, "MI300X")]):
        ax = fig.add_subplot(1, 2, i + 1)
        for j, (label, *_) in enumerate(ARMS):
            for s, step in enumerate(STEPS):
                x, ys = s + (j - 1.5) * 0.2, data[label, step]
                ax.bar(x, statistics.fmean(ys), 0.18, color=COLORS[j], label=label if s == 0 else None)
                ax.plot([x] * len(ys), ys, "k.", ms=2)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xticks(range(len(STEPS)), [f"spike at {s}" for s in STEPS])
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("damage at step 1999 (nats, symlog)" if i == 0 else "")
    n = {s: len(mi["Paired Shrink", s]) for s in STEPS}
    ax.text(0.98, 0.98, f"Paired Shrink n = {n[1000]} / {n[1800]}", transform=ax.transAxes, ha="right", va="top",
            fontsize=6)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=7, frameon=False)
    fig.subplots_adjust(bottom=0.15, top=0.8, wspace=0.3)
    _save(fig, path, [f"{CUDA_11M}/A2_inj*_s*/", f"{MI_V3}/s*_inj*/", MI_PAIRED])


EFFECTS = ["qkv", "mlp", "ln", "qkvxmlp", "qkvxln", "mlpxln", "qkvxmlpxln"]
EFFECT_NAMES = {"qkv": "QKV", "mlp": "MLP", "ln": "LN", "qkvxmlp": "QKV$\\times$MLP", "qkvxln": "QKV$\\times$LN",
                "mlpxln": "MLP$\\times$LN", "qkvxmlpxln": "QKV$\\times$MLP$\\times$LN"}
NOT_REAL = {"mlpxln"}  # passes the frozen rule (p = 0.031) but is 1.6% of MLP and fails 0.05 / 7: read as not real


def fig2(m, path):
    eff = m["factorial"]["effects"]
    fig = Figure(figsize=(8, 3.2))
    ax = fig.add_subplot(1, 2, 1)
    for i, k in enumerate(EFFECTS):
        e = eff[k]
        lo, hi = e["ci95"]
        real = e["real"] and k not in NOT_REAL
        ax.bar(i, e["mean"], color=COLORS[0] if real else "0.75", yerr=[[e["mean"] - lo], [hi - e["mean"]]],
               capsize=2)
        if k in NOT_REAL:
            ax.annotate("not real", (i, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6)
    ax.set_xticks(range(len(EFFECTS)), [EFFECT_NAMES[k] for k in EFFECTS], rotation=45, ha="right", fontsize=6)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_ylabel("effect at s + 300 (nats), 95% BCa CI")
    ax.set_title("2$^3$ effects (grey: not real)", fontsize=9)
    ax = fig.add_subplot(1, 2, 2)
    parts = [("MLP", eff["shapley_mlp"]), ("QKV", eff["shapley_qkv"]), ("LN", eff["shapley_ln"]),
             ("outside (wte, wpe, c_proj)", eff["outside"])]
    total, groups = sum(p[1]["mean"] for p in parts), eff["total"]["mean"]
    for i, (name, e) in enumerate(parts):
        lo, hi = e["ci95"]
        ax.barh(i, e["mean"], color=COLORS[i] if i < 3 else "0.6", xerr=[[e["mean"] - lo], [hi - e["mean"]]],
                capsize=2)
        share = f"{100 * e['mean'] / groups:.1f}% of groups, " if i < 3 else ""
        ax.text(hi, i, f" {share}{100 * e['mean'] / total:.1f}% of all", va="center", fontsize=6)
    ax.set_yticks(range(len(parts)), [p[0] for p in parts], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.032)
    ax.set_xlabel("Shapley share (nats); all = all damage U_mv removes")
    ax.set_title("Shapley shares", fontsize=9)
    fig.subplots_adjust(bottom=0.3, wspace=0.6)
    _save(fig, path, [f"{M2X3}/ (scored by research/autopsy/analyze_module2x3.py)"])


def fig3(m, path):
    per = m["ceiling"]["per_seed"]
    fig = Figure(figsize=(4.5, 3.2))
    ax = fig.add_subplot(1, 1, 1)
    for seed, row in per.items():
        zs = sorted(row, key=float)
        ax.plot([float(z) for z in zs], [row[z]["ratio"] for z in zs], "o-", ms=3, lw=0.8, label=f"seed {seed}")
    for y, txt in ((1.10, "1.10 broken"), (1.05, "1.05 holds"), (0.90, "0.90 (z $\\geq$ 300)")):
        ax.axhline(y, color="0.4", ls="--", lw=0.6)
        ax.text(25, y, txt, fontsize=6, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("planted dose z")
    ax.set_ylabel("echo / D_eff")
    ax.set_title(f"Ceiling test (Prop 3): {m['ceiling']['verdict']}, CUDA T4", fontsize=9)
    ax.legend(fontsize=5, ncol=2)
    fig.subplots_adjust(bottom=0.18, left=0.15)
    _save(fig, path, [f"{M2X3}/ECHO_s*"])


def fig4(sc, path):
    fig = Figure(figsize=(4.5, 4))
    ax = fig.add_subplot(1, 1, 1)
    pts = [(r["pc"]["pi"], r["pi_meas"]) for v in sc["cells"].values() for r in v["seeds"].values()
           if r["pi_meas"] is not None]
    ax.plot(*zip(*pts), "o", ms=3, color=COLORS[0])
    lo, hi = min(min(p) for p in pts), max(max(p) for p in pts)
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.6, ls="--", label="measured = predicted")
    under = sum(m > p for p, m in pts)
    ax.set_xlabel("predicted $\\pi$ (coarse-dose estimator, pc bins)")
    ax.set_ylabel("measured $\\pi$")
    ax.set_title(f"Dose-response kernel: under-predicts in {under} of {len(pts)} seed-cells", fontsize=8)
    ax.legend(fontsize=6)
    fig.subplots_adjust(bottom=0.15, left=0.15)
    _save(fig, path, [f"{MI_V3}/ (scored by research/theory/coarse_dose_kernel.py)"])
    return under, len(pts)


def tables(cuda, a1, mi, m, out: Path):
    head = ["Arm", "spike at 1000", "spike at 1800"]
    note = "damage = val(arm) $-$ val(B$^*$) at step 1999, nats; mean $\\pm$ SD (seeds)"
    _tex(out / "table1a_protective_v_cuda.tex", [f"{CUDA_11M}/A2_inj{{1000,1800}}_s{{1..7}}/*_repair.json"],
         f"Protective v, CUDA (Kaggle T4), c = 30. {note}.", "tab:protective-v-cuda", head,
         [[a[0]] + [_ms(cuda[a[0], s]) for s in STEPS] for a in ARMS])
    _tex(out / "table1b_protective_v_mi300x.tex", [f"{MI_V3}/s{{1..7}}_inj{{1000,1800}}/*_core.json", MI_PAIRED],
         f"Protective v, MI300X, c = 30. {note}. Paired Shrink: seeds 1 to 3 only "
         "(seed 7 ran one spike step before the box ended).", "tab:protective-v-mi300x", head,
         [[a[0]] + [_ms(mi[a[0], s]) for s in STEPS] for a in ARMS])
    eff = m["factorial"]["effects"]

    def row(name, e, real=True):
        lo, hi = e["ci95"]
        return [name, f"{e['mean']:.5f}", f"[{lo:.5f}, {hi:.5f}]", f"{e['p']:.4f}", "yes" if real else "no"]

    rows = [row(EFFECT_NAMES[k], eff[k], eff[k]["real"] and k not in NOT_REAL) for k in EFFECTS]
    rows += [row(f"Shapley {g.upper()}", eff[f"shapley_{g}"], eff[f"shapley_{g}"]["real"])
             for g in ("mlp", "qkv", "ln")]
    rows += [row("groups, Y(111) $-$ Y(000)", eff["total"], eff["total"]["real"]),
             row("outside (residual)", eff["outside"], eff["outside"]["real"])]
    _tex(out / "table2_factorial.tex", [f"{M2X3}/ (research/autopsy/analyze_module2x3.py)"],
         "Module-level 2$^3$ at s + 300, CUDA T4, 7 seeds. MLP$\\times$LN passes the frozen rule (p = 0.031) but is "
         "1.6\\% of MLP and fails 0.05/7; read as not real.", "tab:factorial",
         ["Effect", "Mean (nats)", "95\\% BCa CI", "Sign-flip p", "Real"], rows)
    rows = [[lab] + [_ms(cuda[lab, s]) for s in STEPS] for lab, _ in BASELINES]
    rows += [["\\midrule A1 regime", "one-step clip-off", "surge3, clip 1.0"]]
    rows += [[lab] + [_ms(a1[lab, r]) for r in ("clipoff", "surge3")] for lab, _ in A1_ARMS]
    _tex(out / "table3_paired_vs_baselines.tex",
         [f"{CUDA_11M}/A2_inj{{1000,1800}}_s{{1..7}}/*_repair.json", f"{CUDA_11M}/A1_{{clipoff,surge3}}_s{{1..5}}/"],
         "Paired Shrink vs baselines, CUDA (Kaggle T4) only. Top: A2, c = 30, damage at step 1999. Bottom: A1, "
         "damage at step 1199, 5 seeds. Mean $\\pm$ SD (seeds), nats.", "tab:paired-vs-baselines", head, rows)
    per = m["ceiling"]["per_seed"]
    rows = []
    for z in an.ECHO_Z:
        cell = [r[str(z)] for r in per.values()]
        q = [c["ratio"] for c in cell]
        rows.append([f"{z:g}", f"{cell[0]['D_eff']:.4g}", f"{min(q):.4f}", f"{max(q):.4f}", str(len(q))])
    _tex(out / "table4_ceiling.tex", [f"{M2X3}/ECHO_s* (research/autopsy/analyze_module2x3.py)"],
         f"Ceiling test (Prop 3), CUDA T4: echo / D\\_eff. Verdict: {m['ceiling']['verdict']} (broken if any ratio "
         "$>$ 1.10; holds if all $\\leq$ 1.05 and all at z $\\geq$ 300 are $\\geq$ 0.90).", "tab:ceiling",
         ["z", "D\\_eff", "min ratio", "max ratio", "seeds"], rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/paper")
    out = Path(ap.parse_args(argv).out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    cuda, a1, mi = cuda_a2(), cuda_a1(), mi300x()
    m = an.analyze(str(ROOT / M2X3))
    fig1(cuda, mi, out / "figures" / "fig1_protective_v.pdf")
    fig2(m, out / "figures" / "fig2_factorial.pdf")
    fig3(m, out / "figures" / "fig3_ceiling.pdf")
    under, n = fig4(cdk.score(pv.load(str(ROOT / MI_V3))), out / "figures" / "fig4_dose_kernel.pdf")
    tables(cuda, a1, mi, m, out / "tables")
    print(f"wrote {out}/figures and {out}/tables; kernel under-predicts in {under} of {n} seed-cells")
    for f in sorted(os.listdir(out / "tables")):
        print(f"\n== {f}\n" + (out / "tables" / f).read_text())


if __name__ == "__main__":
    main()
