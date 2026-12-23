"""CPU checks of autopsy/natural_spike.py on a 1-layer toy GPT with random tokens and a planted spike batch (its loss
times 300). They test the plumbing and the replay's algebra; they say nothing about Pythia or OPEN-1B."""

import math

import pytest
import torch

from research.autopsy import natural_spike as ns
from research.model.nanogpt import GPT, GPTConfig

SPIKE, SCALE = 45, 300.0
HP = {"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "wd": 0.0, "clip": None}


def _gpt():
    torch.manual_seed(0)
    return GPT(GPTConfig(block_size=8, vocab_size=32, n_layer=1, n_head=2, n_embd=16, dropout=0.0))


def _batch(step):
    x = torch.randint(0, 32, (4, 9), generator=torch.Generator().manual_seed(step))
    return [(x[:, :-1], x[:, 1:], SCALE if step == SPIKE else 1.0)]


def _loss(model, b):
    return model(b[0], b[1])[1] * b[2]


def _train(model, hp, n):
    """n AdamW steps from step 0; returns the bias-corrected (m, v) by name."""
    opt = ns.make_opt(model, hp)
    ns.run(model, opt, _batch, 0, n, hp, _loss, lambda s: hp["lr"])
    b1, b2 = hp["betas"]
    named = ns._params(model)
    return (
        {k: opt.state[p]["exp_avg"] / (1 - b1**n) for k, p in named},
        {k: opt.state[p]["exp_avg_sq"] / (1 - b2**n) for k, p in named},
    )


def test_revisions_bracket_locate_lr():
    assert ns.bracket(1500) == (1000, 2000) and ns.bracket(300) == (256, 512) and ns.bracket(0) == (0, 1)
    assert ns.REVISIONS[-1] == 143_000 and len(ns.REVISIONS) == 11 + 143
    assert ns.locate({1000: 2.0, 2000: 2.1, 3000: 3.5, 4000: 2.2}) == (2000, 3000)
    assert ns.pythia_lr(0) == 0 and ns.pythia_lr(1430) == pytest.approx(3e-4)
    assert ns.pythia_lr(143_000) == pytest.approx(3e-5)
    assert ns.CATALOG["open-1b"]["spike_steps"] == (1782, 43737)


def test_replay_is_exact_when_the_weights_do_not_move():
    """lr = 0: the replay over every step equals AdamW's own bias-corrected moments."""
    n, hp = 30, {**HP, "lr": 0.0}
    model = _gpt()
    m, v = _train(model, hp, n)
    m2, v2 = ns.replay_moments(model, [_batch(s) for s in range(n)], *hp["betas"], _loss)
    assert ns.rel_err(m2, m) < 1e-4 and ns.rel_err(v2, v) < 1e-4


def test_a_longer_replay_is_closer_when_the_weights_move():
    """Steps 0..39 (before the planted spike): the full window beats 4 steps, whose v is a noisy 4-sample mean."""
    n, hp = 40, {**HP, "lr": 1e-5}
    model = _gpt()
    _, v = _train(model, hp, n)
    errs = []
    for k in (4, n):
        errs.append(ns.rel_err(ns.replay_moments(model, [_batch(s) for s in range(n - k, n)], 0.9, 0.95, _loss)[1], v))
    assert errs[1] < errs[0] / 2 and errs[1] < 0.2, errs


def test_arm_state():
    t = torch.tensor
    post = {"w": {"a": t([9.0, 9.0])}, "m": {"a": t([2.0, -2.0])}, "v": {"a": t([4.0, 1.0])}, "adam_step": 7}
    clean = {"w": {"a": t([0.0, 0.0])}, "m": {"a": t([0.5, 0.5])}, "v": {"a": t([1.0, 4.0])}, "adam_step": 6}
    assert ns.arm_state("B*", post, clean) is clean and ns.arm_state("none", post, clean) is post
    wipe = ns.arm_state("v_wipe", post, clean)
    assert wipe["v"]["a"].eq(0).all() and wipe["m"] is post["m"]
    both = ns.arm_state("clean_both", post, clean)
    assert both["m"] is clean["m"] and both["v"] is clean["v"] and both["w"] is post["w"] and both["adam_step"] == 7
    paired = ns.arm_state("paired_shrink", post, clean)
    assert paired["m"]["a"].tolist() == [1.0, -2.0] and paired["v"] is clean["v"] and paired["w"] is post["w"]
    with pytest.raises(ValueError):
        ns.arm_state("nope", post, clean)


def test_audit_dates_the_planted_spike_and_runs_every_arm():
    model = _gpt()
    _train(model, HP, 40)
    probe = _batch(10**7)

    def eval_fn(m):
        with torch.no_grad():
            return float(_loss(m, probe[0]))

    out = ns.audit(model, _batch, 40, SPIKE, hp=HP, k=20, steps=12, loss_fn=_loss, eval_fn=eval_fn)
    d = out["dates"]
    assert math.isnan(d["clean"]["age"]) and math.isnan(d["rebuilt_s0"]["age"]), d
    assert abs(d["post"]["age"] - out["true_age"]) < 1.5, d
    assert out["gate_max_abs_delta"] == 0.0
    arms = out["arms"]
    assert set(arms) == {"B*", *ns.ARMS} and all(len(a["losses"]) == 12 for a in arms.values())
    assert len({arms[a]["losses"][0] for a in ns.ARMS}) == 1  # w stays spiked in every arm: same first loss
    for a in ("none", "paired_shrink", "clean_both"):
        assert math.isfinite(arms[a]["extra_loss"]) and math.isfinite(arms[a]["extra_eval"]), a


def test_load_open1b_reads_a_dcp_checkpoint_by_position(tmp_path):
    import torch.distributed.checkpoint as dcp

    model = _gpt()
    opt = ns.make_opt(model, HP)
    ns.run(model, opt, _batch, 0, 3, HP, _loss, lambda s: HP["lr"])
    names = [n for n, _ in ns._params(model)]
    weights = {n: p.detach() for n, p in ns._params(model)}
    dcp.save({"model": weights, "optim": opt.state_dict()}, checkpoint_id=str(tmp_path))
    snap = ns.load_open1b(str(tmp_path), names)
    assert snap["adam_step"] == 3
    for n, p in ns._params(model):
        assert torch.equal(snap["w"][n], p.detach())
        assert torch.equal(snap["m"][n], opt.state[p]["exp_avg"])
        assert torch.equal(snap["v"][n], opt.state[p]["exp_avg_sq"])
    with pytest.raises(ValueError):
        ns.load_open1b(str(tmp_path), names[:-1])


def test_open1b_checkpoints_bracket_both_spikes():
    from research.gpu import open1b_run

    assert open1b_run.checkpoints(1782) == (1700, 1800) and open1b_run.checkpoints(43737) == (43700, 43800)
    assert open1b_run.checkpoints(1800) == (1800, 1900)


def test_open1b_run_spike_starts_from_the_released_state(tmp_path):
    """A toy DCP 'release' at step 40: the audit must start from its w, m, v (not the replay) and run every arm."""
    import types

    import torch.distributed.checkpoint as dcp

    from research.gpu import open1b_run
    from research.harness.determinism import capture_rng_state

    model = _gpt()
    opt = ns.make_opt(model, HP)
    ns.run(model, opt, _batch, 0, 40, HP, _loss, lambda s: HP["lr"])
    weights = {n: p.detach() for n, p in ns._params(model)}
    dcp.save({"model": weights, "optim": opt.state_dict()}, checkpoint_id=str(tmp_path / "step40"))
    host = types.SimpleNamespace(model=lambda device: _gpt(), batch_fn=_batch, loss_fn=_loss, TOKENS_PER_STEP=1e6)
    out = open1b_run.run_spike(host, SPIKE, str(tmp_path / "step{step}"), steps=6, k=20, every=10)
    assert out["checkpoints"] == [40, 50] and out["skip"] == open1b_run.SKIP and out["gate_max_abs_delta"] == 0.0
    assert set(out["arms"]) == {"B*", *ns.ARMS} and all(len(a["losses"]) == 6 for a in out["arms"].values())
    assert all(math.isfinite(e) and e > 0 for e in out["replay_rel_err"].values()), out["replay_rel_err"]
    released = ns.load_open1b(str(tmp_path / "step40"), list(weights))
    released["rng_state"] = capture_rng_state()
    fresh = _gpt()
    want = ns.date_state(fresh, ns.make_opt(fresh, ns.OPEN_1B), released, _batch, _loss)
    got = out["dates"]["released_s0"]  # excesses, not the dict: a NaN age never equals itself
    assert (got["excess_m"], got["excess_v"]) == (want["excess_m"], want["excess_v"])
    assert set(out["dates"]) == {"released_s0", "post", "clean"}
