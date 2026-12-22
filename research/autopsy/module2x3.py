"""Module-level 2^3 moment factorial (docs/research/spec_module_2x3.md; Prop 5 in research/theory/propositions.md).

Arm `Px<c>|G<q><m><l>@<tau>`: the planted spike, then at lag tau the RML undo of m and v on every group whose bit
(order QKV, MLP, LN) is 0. A bit of 1 keeps B0's (m, v). The 111 arm is `Px<c>` itself. Weights and the moments of all
other parameters stay B0's.
"""

from __future__ import annotations

import itertools

GROUPS = ("qkv", "mlp", "ln")
BITS = [b for b in itertools.product("01", repeat=3) if b != ("1", "1", "1")]


def group_of(name: str) -> str | None:
    """The group of a parameter name: qkv, mlp or ln (a bias goes with its module), else None."""
    parts = name.split(".")[:-1]  # drop weight / bias
    if parts[-2:] == ["attn", "c_attn"]:
        return "qkv"
    if len(parts) > 1 and parts[-2] == "mlp" and parts[-1] in ("c_fc", "c_proj"):
        return "mlp"
    if parts and parts[-1] in ("ln_1", "ln_2", "ln_f"):
        return "ln"
    return None


class UndoneGroups:
    """The names `undo.undo` may edit: a parameter is in if its group is one of `groups`."""

    def __init__(self, groups):
        self.groups = frozenset(groups)

    def __contains__(self, name):
        return group_of(name) in self.groups


def arm_names(coefs, taus) -> list[str]:
    """The arms this battery adds to B*, B0 and the placebos: Px<c>, its full undo and the seven hybrids, per tau."""
    names = []
    for c in coefs:
        names.append(f"Px{c:g}")
        for t in taus:
            names += [f"Px{c:g}|U_mv@{t}"] + [f"Px{c:g}|G{''.join(b)}@{t}" for b in BITS]
    return names


def branches(cfg, recipe, log0, coefs, taus, extra) -> dict:
    """{name: Branch} for `arm_names`, planting B0's recorded window gradient delta at c times its size."""
    from research.autopsy import undo
    from research.autopsy.probes import chain_opt, dose_meter, plant, planted_clean_fn, spike_delta
    from research.harness.fork import Branch

    window = list(range(recipe.inject_step, recipe.inject_step + recipe.width))
    deltas = {s: spike_delta(log0, s) for s in window}
    br = {}
    for c in coefs:
        plants = [plant(deltas[s], {s: c}) for s in window]
        px = extra[f"Px{c:g}"] = {}
        br[f"Px{c:g}"] = Branch(f"Px{c:g}", None, cfg, chain_opt(*plants, dose_meter(deltas, c, px)))
        for t in taus:
            arms = [(f"Px{c:g}|U_mv@{t}", None)]
            arms += [
                (f"Px{c:g}|G{''.join(b)}@{t}", UndoneGroups(g for g, bit in zip(GROUPS, b) if bit == "0"))
                for b in BITS
            ]
            for name, only in arms:
                log = undo.new_log()
                rec = undo.as_record_hook(
                    log, window, clean_fn=lambda s, ctx, c=c: planted_clean_fn(deltas[s], {s: c})(s, ctx)
                )
                pre = undo.as_undo_pre_step(log, undo.undo_step(window[-1], t), "mv", only)
                br[name] = Branch(name, pre, cfg, chain_opt(*plants, rec))
    return br


def ratio_hook(inject: int, out: list, ages: int = 60):
    """`on_step` appending sum m^2 / sum v over all parameters after each step of ages 0 to `ages` - 1 (the Prop 2
    baseline, spec "Ride-along tests" (b); the ratio of autopsy/head_to_head.py)."""

    def on_step(step, info):
        if inject <= step < inject + ages:
            s = [(q["exp_avg"], q["exp_avg_sq"]) for q in info["opt"].state.values()]
            out.append(sum(float(m.double().pow(2).sum()) for m, _ in s) / sum(float(v.double().sum()) for _, v in s))

    return on_step
