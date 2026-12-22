"""CPU checks for the clean-kick test (docs/research/spec_clean_kick.md)."""

import math
from types import SimpleNamespace

import numpy as np
import torch

from research.autopsy import clean_kick as ck


def test_paired_repair_never_raises_v_or_m_and_has_no_nan_at_zero():
    m = torch.tensor([1.0, -2.0, 3.0, 0.5])
    v = torch.tensor([4.0, 1.0, 0.0, 9.0])
    m2, v2, fell = ck.paired_repair(m, v, torch.tensor([1.0, 5.0, 0.0, 0.0]))
    assert torch.equal(v2, torch.tensor([1.0, 1.0, 0.0, 0.0])) and torch.equal(m2, torch.tensor([0.5, -2.0, 0.0, 0.0]))
    assert torch.isfinite(m2).all() and (m2.abs() <= m.abs()).all() and (v2 <= v).all() and fell == 0.5


def test_paired_repair_does_nothing_when_saved_v_is_not_lower():
    m, v = torch.randn(100), torch.rand(100) + 0.1
    m2, v2, fell = ck.paired_repair(m, v, v + 1)
    assert torch.equal(m2, m) and torch.equal(v2, v) and fell == 0


def _ctx(betas=(0.9, 0.95)):
    opt = SimpleNamespace(param_groups=[{"betas": betas, "lr": 3e-4}])
    return {"opt": opt, "cfg": {"optim": {"betas": list(betas), "lr": 3e-4}, "train": {"max_steps": 10**6}}}


def test_dip_restores_both_betas_and_a_base_dip_changes_nothing():
    ctx = _ctx()
    hook = ck.dip(10, 20, beta1=0.0, beta2=0.99)
    for step, want in [(9, (0.9, 0.95)), (10, (0.0, 0.99)), (29, (0.0, 0.99)), (30, (0.9, 0.95))]:
        hook(step, ctx)
        assert ctx["opt"].param_groups[0]["betas"] == want
    ck.dip(10, 20, beta1=0.9)(10, ctx)
    assert ctx["opt"].param_groups[0]["betas"] == (0.9, 0.95)


def test_smooth_lr_spends_the_kicks_extra_total():
    ctx, total = _ctx(), 0.0
    hook = ck.smooth_lr(ctx["cfg"], 160, 10, steps=500)
    for step in range(160, 660):
        hook(step, ctx)
        total += ctx["opt"].param_groups[0]["lr"] - 3e-4
    assert math.isclose(total, 9 * 3e-4, rel_tol=1e-9)


def test_noise_matches_the_norm_of_the_kicks_weight_change():
    clean = {"w": (torch.zeros(50), None, None)}
    p = torch.zeros(50)
    ck.noise_edit(clean, {"w": (torch.full((50,), 0.2), None, None)})("w", p, None)
    assert math.isclose(float(p.norm()), 0.2 * 50**0.5, rel_tol=1e-6)


def test_swaps_copy_and_leave_the_rest():
    p, state = torch.zeros(3), {"exp_avg": torch.zeros(3), "exp_avg_sq": torch.zeros(3)}
    src = {"n": (torch.ones(3), torch.full((3,), 2.0), torch.full((3,), 3.0))}
    ck.swap_edit(src, mv=True)("n", p, state)
    assert not p.any() and torch.equal(state["exp_avg"], src["n"][1]) and torch.equal(state["exp_avg_sq"], src["n"][2])
    state["exp_avg"].add_(1)
    assert torch.equal(src["n"][1], torch.full((3,), 2.0))  # no shared storage
    ck.swap_edit(src, w=True)("n", p, state)
    assert torch.equal(p, src["n"][0]) and torch.equal(state["exp_avg"], torch.full((3,), 3.0))


def test_response_rule():
    clean = [1.0] * 6
    assert ck.response([1.0, 1.2, 1.1, 1.0, 1.0, 1.0], clean) == (True, 3)
    assert ck.response([1.0, 1.01, 1.0, 1.0, 1.0, 1.0], clean) == (False, 0)
    assert ck.response([1.0, 1.2, 1.2, 1.2, 1.2, 1.2], clean) == (False, 6)
    assert ck.response([1.0, float("nan")] + [float("nan")] * 4, clean)[0] is False


def test_end_to_end_on_a_tiny_model(tmp_path):
    for split in ("train", "val"):
        np.random.default_rng(0).integers(0, 64, 20000, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    cfg = {
        "model": dict(n_layer=1, n_head=2, n_embd=16, block_size=8, vocab_size=64, bias=False, dropout=0),
        "optim": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8, "grad_clip": 1.0},
        "train": {"batch_size": 4, "grad_accum": 1, "max_steps": 100},
    }
    c = ck._with(cfg, betas=ck.BETAS, max_steps=30)
    c["seed"] = 1
    snap = ck.prime(c, str(tmp_path), (8,), "cpu")[8]
    val = ck.heldout_steps(str(tmp_path), 4, 8)[:2]
    args = (c, str(tmp_path), snap)
    kw = {"oracle_arms": True, "device": "cpu", "steps": 12, "horizons": (1, 12)}

    arms, _ = ck.stage1_fork(*args, 1, 3, val, **kw)  # k = 1: the kick is no kick
    for name in ("kick", "smooth_lr", "noise", "F1_swap_ceiling", "F2_reverse_swap"):
        assert arms[name]["losses"] == arms["clean"]["losses"], name

    arms, twins = ck.stage1_fork(*args, 30, 3, val, **kw)
    assert set(twins) == {12} and set(twins[12]) == {"average", "control", "mean_of_losses", "pass"}
    assert arms["kick"]["losses"] != arms["clean"]["losses"]
    for name in ("kick_repair", "F1_swap_ceiling", "F2_reverse_swap", "F3_old_memory"):
        assert arms[name]["losses"][:4] == arms["kick" if name != "F2_reverse_swap" else name]["losses"][:4], name
    assert 0 <= arms["kick_repair"]["v_fell"] <= 1
    assert set(ck.verdict(arms, 12)) >= {"go", "margin", "minus_clean", "excluded"}

    _, tw = ck.stage1_fork(*args, 30, 3, val, **{**kw, "horizons": (1,)})
    assert abs(tw[1]["average"]) < 1e-4  # the step is linear in the LR: the twins average back to clean

    stage0 = ck.stage0(c, str(tmp_path), {8: snap}, "cpu", steps=12, dip_len=3, long_len=5)
    assert set(stage0[8]) >= {"clean", "kick3", "kick30", "b1=0.5", "b1=0.0", "b2=0.99", "b2=0.995"}

    kw = {"forks": (8,), "tap_forks": (6, 8), "steps0": 12, "steps1": 12, "tap_steps": 24, "gate_steps": 4}
    res = ck.run(cfg, str(tmp_path), tmp_path / "o.json", device="cpu", **kw)
    assert res["gate"] == 0.0 and (tmp_path / "o.json").exists()
    assert set(res["ringdown"]) == {6, 8} and all("halving" in t for t in res["ringdown"].values())


def test_ringdown_recovers_a_known_eta_h_on_a_quadratic():
    n, b = 60, 0.9
    want = ck.eta_h(10, n)  # the sharpness whose ringing sits at bin 10
    w, m, ys = 1.0, 0.0, []
    for _ in range(n):
        ys.append(w)
        m = b * m + (1 - b) * want * w  # fixed v, so lr * curvature / precond = `want`
        w -= m
    ys[30] += 1e-6  # a flat noise floor, so the median is not rounding error
    assert ck.peak_bin(torch.tensor(ys, dtype=torch.float64)) == 10
    assert ck.peak_bin(torch.zeros(n)) is None


def test_twin_mean_leaves_both_runs_unchanged():
    a, b = {"w": torch.ones(3)}, {"w": torch.full((3,), 3.0)}
    assert torch.equal(ck.mean_weights(a, b)["w"], torch.full((3,), 2.0))
    assert torch.equal(a["w"], torch.ones(3)) and torch.equal(b["w"], torch.full((3,), 3.0))
