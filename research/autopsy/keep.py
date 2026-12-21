"""Run mve's repair battery with only the arms you name, plus paired-shrink and planted-dose arms. mve.py is unchanged.

    python -m research.autopsy.keep --keep "B*,B0,Bvreset,RML@3,Bzclip,Bspam,Paired@0" -- <mve args> --battery repair

Extra arms:
  Paired@0          the real spike; one step after the window, undo v's share and shrink m with v (Spec 1, arm 4).
  Px<c>             plant c * G at the inject step on the clean stream (G = the corrupt batch's clipped gradient
                    minus the clean one, as mve's phase b), with no repair. Width 1 only.
  Px<c>|U_v@0, Px<c>|U_mv@0, Px<c>|Paired@0   undo v / undo m+v / paired shrink, one step after the plant.
  Px<c>|Bzclip, Px<c>|Bspam   ZClip or SPAM with the dose planted BEFORE their hook, so they see it. Every other
                    Px arm keeps the trunk clip, which runs before the plant: a spike that got past the clip.
"""

import copy
import sys

from research.autopsy import mve


def _dose_arms(cfg, recipe, data_dir, snap, br, extra, doses):
    import torch

    from research.autopsy import from_prereg, paired_shrink, undo
    from research.autopsy.probes import chain_opt, plant, planted_clean_fn
    from research.harness.fork import Branch

    if recipe.width != 1:
        raise SystemExit("Px arms plant one step: use --width 1")
    s = recipe.inject_step
    G = from_prereg.spike_deltas(cfg, data_dir, snap, "cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for c in doses:
        px = f"Px{c:g}"
        out[px] = Branch(px, None, cfg, plant(G, {s: c}))
        for arm in ("U_v@0", "U_mv@0", "Paired@0"):
            name, log = f"{px}|{arm}", undo.new_log()
            rec = undo.as_record_hook(log, [s], clean_fn=planted_clean_fn(G, {s: c}))
            if arm == "Paired@0":
                extra[name] = {}
                pre = paired_shrink.repair(log, s + 1, "paired", extra[name])
            else:
                pre = undo.as_undo_pre_step(log, s + 1, arm[2:].split("@")[0])
            out[name] = Branch(name, pre, cfg, chain_opt(plant(G, {s: c}), rec))
        for base in ("Bzclip", "Bspam"):
            b, name = br[base], f"{px}|{base}"  # own copy: run_branch can't deep-copy a hook inside a closure
            out[name] = Branch(name, None, b.cfg, chain_opt(plant(G, {s: c}), copy.deepcopy(b.pre_opt_step)))
    return out


def _repair(orig, keep):
    def battery(cfg, recipe, data_dir, snap, lag, detector_t0=None, extra=None, cwb_arms=False):
        br = orig(cfg, recipe, data_dir, snap, lag, detector_t0, extra, cwb_arms)
        if "Paired@0" in keep:
            from research.autopsy import paired_shrink, undo
            from research.harness.fork import Branch, compose

            window = list(range(recipe.inject_step, recipe.inject_step + recipe.width))
            log, extra["Paired@0"] = undo.new_log(), {}
            fix = paired_shrink.repair(log, undo.undo_step(window[-1], 0), "paired", extra["Paired@0"])
            hook = undo.as_record_hook(log, window, data_dir=data_dir)
            br["Paired@0"] = Branch("Paired@0", compose(recipe.pre_step, fix), cfg, hook)
        doses = sorted({float(n[2:].split("|")[0]) for n in keep if n.startswith("Px")})
        if doses:
            br.update(_dose_arms(cfg, recipe, data_dir, snap, br, extra, doses))
        return {n: b for n, b in br.items() if n in keep}

    return battery


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    keep = set(argv[argv.index("--keep") + 1].split(","))
    mve.repair_battery = _repair(mve.repair_battery, keep)
    mve.main(argv[argv.index("--") + 1 :])


if __name__ == "__main__":
    main()
