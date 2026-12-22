"""CPU checks of paired shrink's log-free v targets (docs/research/spec_logfree_paired_shrink.md, Option B, checks
(i) to (v)). Simulated Adam moments test the targets' arithmetic; a 1-layer GPT tests the refusal and the data rule.
Whether a target repairs an LLM is the Kaggle run's question, not CI's."""

import math

import pytest
import torch

from research.autopsy import paired_shrink as ps
from research.data import prepare
from research.harness import trunk
from research.harness.fork import run_fork
from research.harness.snapshot import capture
from research.harness.trunk import train_forward
from research.localizer import isochron as iso
from research.tests.test_baselines import _CFG, _data_dir, _fresh, _tmpdir

B1, B2, N = 0.9, 0.95, 100_000
HIT = slice(0, N // 2)


def _exact(t, seed=0):
    """A state whose m holds only the age-t gradient (m = a g0, v = b g0^2 + V), and the same with a spike h at t."""
    gen = torch.Generator().manual_seed(seed)
    g0, V, h = (torch.randn(N, generator=gen, dtype=torch.float64) for _ in range(3))
    V, h = V.abs() + 0.1, 30 * h
    a, b = (1 - B1) * B1**t, (1 - B2) * B2**t
    return (a * g0, b * g0**2 + V), (a * (g0 + h), b * (g0 + h) ** 2 + V), (b, V, g0 + h)


@pytest.mark.parametrize("t", [0, 3])
def test_shock_null_cancels_a_spike_of_any_size_exactly(t):
    # (i), exact form: shock-null sees v - m^2 / R(t), which a spike at age t leaves unchanged, whatever its size.
    (mc, vc), (m, v), _ = _exact(t)
    want = ps.target_v("shock_null", mc, vc, None, t, B1, B2)
    assert float(want.min()) > 0  # before the blind age: nothing clamped, so the check is not vacuous
    assert torch.allclose(ps.target_v("shock_null", m, v, None, t, B1, B2), want, rtol=1e-9, atol=1e-8)


def _twins(z, age):
    """(m, v) at `age` of a spiked and a clean Adam state on the same noise; a spike of z sigma hits half the coords."""
    m0 = torch.randn(N, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * iso.kappa(B1) ** 0.5
    out = []
    for dose in (z, 0.0):
        gen, m, v = torch.Generator().manual_seed(1), m0.clone(), torch.ones(N, dtype=torch.float64)
        for t in range(age + 1):
            g = torch.randn(N, generator=gen, dtype=torch.float64)
            if t == 0:
                g[HIT] += dose
            m, v = B1 * m + (1 - B1) * g, B2 * v + (1 - B2) * g**2
        out.append((m, v))
    return out


@pytest.mark.parametrize("age", [0, 3])
def test_shock_null_with_the_true_age_removes_most_of_the_excess_but_reads_high(age):
    # (i), with independent noise: the target is right on average before its clamp, but the clamp at 0 lifts it. At
    # z = 30 the spiked v holds ~40 times the clean v as excess; shock-null keeps under a fifth of that excess, yet its
    # v is still several times the clean v (~3.9x at age 0, ~5.9x at 3), so paired shrink with it shrinks m less than
    # the log target does. The Kaggle run must read B1 with this in mind.
    (m, v), (_, vc) = _twins(30.0, age)
    got = ps.target_v("shock_null", m, v, None, age, B1, B2)
    excess, left, clean = (float(x[HIT].mean()) for x in (v - vc, got - vc, vc))
    assert left < 0.2 * excess
    assert left > 0.5 * clean


def test_a_dating_error_moves_shock_null_by_the_formula():
    # (ii): with a wrong age t', v - m^2/R(t') = V + b (g0 + h)^2 (1 - R(t)/R(t')), since m^2 = b R(t) (g0 + h)^2.
    t = 2
    _, (m, v), (b, V, gh) = _exact(t)
    k, r = iso.kappa(B1), iso.ratio(t, B1, B2)
    for tw in (1.0, 2.5, 3.0):
        rw = iso.ratio(tw, B1, B2)
        want = ((V + b * gh**2 * (1 - r / rw)) / (1 - k / rw)).clamp_min(0)
        assert torch.allclose(ps.target_v("shock_null", m, v, None, tw, B1, B2), want, rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("target", ["shock_null", "fresh"])
def test_every_target_keeps_the_honest_adam_bound(target):
    # (iii): |m| <= C sqrt(v) before gives |m'| <= C sqrt(v') after, with v' the target and m' = shrink(m, v, v').
    gen, C = torch.Generator().manual_seed(2), 3.0
    v = torch.rand(N, generator=gen, dtype=torch.float64) * 2
    v[:100] = 0
    m = (torch.rand(N, generator=gen, dtype=torch.float64) * 2 - 1) * C * v.sqrt()
    g2 = torch.rand(N, generator=gen, dtype=torch.float64)
    g2[::7] = 0  # coordinates no fresh batch reached: "fresh" keeps their v
    new_v = ps.target_v(target, m, v, g2, 1.0, B1, B2)
    new_m, _ = ps.shrink(m, v, new_v)
    assert bool((new_m.abs() <= C * new_v.sqrt() * (1 + 1e-9)).all())
    if target == "fresh":
        assert torch.equal(new_v[::7], v[::7]) and torch.equal(new_v[1::7], g2[1::7])


def _spy(seen, src, real):
    def get_batch(split, step, *a, **k):
        seen.append((src, step))
        return real(split, step, *a, **k)

    return get_batch


def test_an_undatable_state_is_left_bit_for_bit_and_the_data_stream_never_moves(monkeypatch):
    # (iv) and (v). Three steps into training, v is about 0.14 of the fresh g2, so Isochron returns NaN: both
    # log-free targets must leave the fork bit for bit as the plain fork, and the fresh batches must come only from
    # FRESH_SLOT on, with the training stream's slots unchanged. The true-age arms skip the dating and do edit the
    # state, which shows the check is not vacuous.
    seen = []
    for mod, src in ((prepare, "fresh"), (trunk, "train")):  # trunk binds its own name at import
        monkeypatch.setattr(mod, "get_batch", _spy(seen, src, mod.get_batch))
    with _tmpdir() as d:
        data = _data_dir(d)
        model, opt = _fresh()
        train_forward(model, opt, _CFG, data, 0, 3, "cpu")
        snap = capture(model, opt, step=3)

        def fork(**kw):
            stats, got = {}, {}

            def grab(step, info):
                for n, p in info["model"].named_parameters():
                    s = info["opt"].state[p]
                    got[n] = (p.detach().clone(), s["exp_avg"].clone(), s["exp_avg_sq"].clone())

            pre = ps.repair(None, 4, "paired", stats, data_dir=data, **kw) if kw else None
            seen.clear()
            losses = run_fork(_CFG, data, snap, steps=2, device="cpu", seed=False, pre_step=pre, on_step=grab)
            return losses, got, stats, list(seen)

        losses, plain, _, plain_seen = fork()
        assert plain_seen == [("train", 3), ("train", 4)]
        fresh_slots = [("fresh", ps.FRESH_SLOT + j) for j in range(ps.FRESH_K)]
        for target in ("shock_null", "fresh"):
            got_losses, got, stats, got_seen = fork(target=target)
            assert stats["refused"] and math.isnan(stats["date"])
            assert got_losses == losses
            assert all(torch.equal(x, y) for n in plain for x, y in zip(got[n], plain[n]))
            assert got_seen == [("train", 3)] + fresh_slots + [("train", 4)]
            _, forced, stats, _ = fork(target=target, age=0)
            assert not stats["refused"] and "date" not in stats
            assert any(not torch.equal(forced[n][2], plain[n][2]) for n in plain)
