"""CPU checks for research/repair/operator.py: selective edits touch only the localized rows, selective undo
matches RML-1's undo bitwise when it covers everything, overlaps edit once, and the snapshot path matches."""

import pytest
import torch

from research.autopsy import undo
from research.repair import operator as op


def _model_opt():
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 6)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(4, 8)).square().mean().backward()
        opt.step()
    return model, opt


def _loc(groups, selected=None):
    full = {
        gid: {"tensor": t, "rows": rows, "score": 1.0, "sign": 1, "channel": ch}
        for gid, (t, rows, ch) in groups.items()
    }
    return {
        "groups": full,
        "selected": list(full) if selected is None else selected,
        "method": "test",
        "ref": "vbar",
        "t": 10,
        "cost_gpu_s": 0.0,
    }


def _moments(opt):
    return [(st["exp_avg"].clone(), st["exp_avg_sq"].clone()) for st in opt.state.values()]


def _log(model, steps=(7, 8)):
    torch.manual_seed(1)
    return {
        s: {n: (torch.randn_like(p).double(), torch.rand_like(p).double()) for n, p in model.named_parameters()}
        for s in steps
    }


def test_reset_v_edits_only_selected_rows_and_channel():
    model, opt = _model_opt()
    w0 = model.weight.detach().clone()
    (m0, v0), (mb0, vb0) = _moments(opt)
    loc = _loc({"a": ("weight", [2, 5], "v"), "b": ("bias", None, "v")}, selected=["a"])
    n = op.apply(model, opt, loc, "reset")
    st = opt.state[model.weight]
    assert n == 3 * 8
    assert bool((st["exp_avg_sq"][2:5] == 0).all())
    assert torch.equal(st["exp_avg_sq"][:2], v0[:2]) and torch.equal(st["exp_avg_sq"][5:], v0[5:])
    assert torch.equal(st["exp_avg"], m0) and torch.equal(model.weight, w0)
    assert torch.equal(opt.state[model.bias]["exp_avg_sq"], vb0)  # unselected group untouched


def test_selective_undo_over_everything_matches_rml1_bitwise():
    model, opt = _model_opt()
    log = _log(model)
    ref_model, ref_opt = _model_opt()
    undo.undo(ref_model, ref_opt, log, at_step=11, channels="mv")
    loc = _loc({"w": ("weight", None, "m+v"), "b": ("bias", None, "m+v")})
    op.apply(model, opt, loc, "undo", log=log, at_step=11)
    for (m, v), (rm, rv) in zip(_moments(opt), _moments(ref_opt)):
        assert torch.equal(m, rm) and torch.equal(v, rv)


def test_overlapping_groups_undo_once():
    m1, o1 = _model_opt()
    m2, o2 = _model_opt()
    log = _log(m1)
    one = _loc({"a": ("weight", [0, 4], "v")})
    two = _loc({"a": ("weight", [0, 3], "v"), "b": ("weight", [1, 4], "v")})
    op.apply(m1, o1, one, "undo", log=log, at_step=11)
    op.apply(m2, o2, two, "undo", log=log, at_step=11)
    assert torch.equal(o1.state[m1.weight]["exp_avg_sq"], o2.state[m2.weight]["exp_avg_sq"])


def test_restore_and_clamp_toward_ref():
    model, opt = _model_opt()
    v = opt.state[model.weight]["exp_avg_sq"]
    v0 = v.clone()
    ref = {"weight": torch.full_like(v, 1e-4)}
    loc = _loc({"a": ("weight", [0, 2], "v")})
    op.apply(model, opt, loc, "restore", ref=ref, alpha=0.0)
    assert torch.allclose(v, v0, rtol=0, atol=0)  # alpha=0 is a no-op (up to fp64 round trip)
    op.apply(model, opt, loc, "restore", ref=ref, alpha=1.0)
    assert torch.equal(v[:2], ref["weight"][:2]) and torch.equal(v[2:], v0[2:])
    v.copy_(v0)
    op.apply(model, opt, loc, "restore", ref=ref, alpha=0.5)  # halfway in log space: sqrt(v * T)
    assert torch.allclose(v[:2], (v0[:2].double() * 1e-4).sqrt().float(), rtol=1e-6, atol=0)
    assert torch.equal(v[2:], v0[2:])
    v.copy_(v0)
    ref["bias"] = torch.full_like(opt.state[model.bias]["exp_avg_sq"], 1e-4)  # global clamp needs every tensor's ref
    op.apply(model, opt, None, "clamp", channels="v", ref=ref, band=(0.5, 2.0))
    assert bool(((v >= 0.5e-4 * (1 - 1e-6)) & (v <= 2e-4 * (1 + 1e-6))).all())


@pytest.mark.parametrize("mode", op.MODES)
def test_every_mode_leaves_w_and_the_step_counter_alone(mode):
    model, opt = _model_opt()
    w0 = [p.detach().clone() for p in model.parameters()]
    steps0 = [st["step"].clone() for st in opt.state.values()]
    v0 = opt.state[model.weight]["exp_avg_sq"].clone()
    ref = {n: torch.full_like(p, 1e-4) for n, p in model.named_parameters()}
    op.apply(model, opt, None, mode, channels="v", ref=ref, log=_log(model), at_step=11)
    assert not torch.equal(opt.state[model.weight]["exp_avg_sq"], v0)  # the edit happened
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), w0))
    assert all(torch.equal(st["step"], s) for st, s in zip(opt.state.values(), steps0))


def test_bad_inputs_raise():
    model, opt = _model_opt()
    with pytest.raises(KeyError):
        op.apply(model, opt, _loc({"a": ("nope", None, "v")}), "reset")
    with pytest.raises(ValueError):  # restore has no m reference
        op.apply(model, opt, _loc({"a": ("weight", None, "m")}), "restore", ref={"weight": torch.ones(6, 8)})
    with pytest.raises(ValueError):  # undo before the window ends
        op.apply(model, opt, _loc({"a": ("weight", None, "v")}), "undo", log=_log(model), at_step=8)
    with pytest.raises(ValueError):
        op.apply(model, opt, None, "reset")  # global needs explicit channels


def test_repair_on_snapshot_matches_apply_and_leaves_input_alone():
    model, opt = _model_opt()
    names = dict(model.named_parameters())
    snap = {
        "w": {n: p.detach().clone() for n, p in names.items()},
        "m": {n: opt.state[p]["exp_avg"].clone() for n, p in names.items()},
        "v": {n: opt.state[p]["exp_avg_sq"].clone() for n, p in names.items()},
        "step": 11,
    }
    v_before = snap["v"]["weight"].clone()
    log = _log(model)
    loc = _loc({"a": ("weight", [1, 3], "m+v")})
    out = op.repair(snap, loc, "undo", log=log, at_step=11, betas=(0.9, 0.95))
    op.apply(model, opt, loc, "undo", log=log, at_step=11)
    assert torch.equal(snap["v"]["weight"], v_before)
    assert torch.equal(out["v"]["weight"], opt.state[model.weight]["exp_avg_sq"])
    assert torch.equal(out["m"]["weight"], opt.state[model.weight]["exp_avg"])


def test_pre_step_fires_once_at_its_step():
    model, opt = _model_opt()
    v0 = opt.state[model.weight]["exp_avg_sq"].clone()
    hook = op.as_pre_step(_loc({"a": ("weight", None, "v")}), "reset", at_step=5)
    hook(4, {"model": model, "opt": opt})
    assert torch.equal(opt.state[model.weight]["exp_avg_sq"], v0)
    hook(5, {"model": model, "opt": opt})
    assert bool((opt.state[model.weight]["exp_avg_sq"] == 0).all())
