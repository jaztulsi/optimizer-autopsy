"""CPU checks of localizer/isochron.py on simulated Adam moments with independent noise, which is what the lemma
assumes. They say nothing about an LLM; autopsy/head_to_head.py reports the same dates on a GPT."""

import math

import pytest
import torch

from research.localizer import isochron as iso

B1, N = 0.9, 100_000
HIT = slice(0, N // 2)


def _sim(z, b2, last):
    """[(m, v, summed update)] for ages 0..last after a spike of z sigma on half the coordinates."""
    gen = torch.Generator().manual_seed(0)
    m = torch.randn(N, generator=gen, dtype=torch.float64) * iso.kappa(B1) ** 0.5
    v, w, out = torch.ones_like(m), torch.zeros_like(m), []
    for t in range(last + 1):
        g = torch.randn(N, generator=gen, dtype=torch.float64)
        if t == 0:
            g[HIT] += z
        m, v = B1 * m + (1 - B1) * g, b2 * v + (1 - b2) * g**2
        w = w + m / v.sqrt()
        out.append((m, v, w))
    return out


def _fresh():
    gen = torch.Generator().manual_seed(1)
    return sum(torch.randn(N, generator=gen, dtype=torch.float64) ** 2 for _ in range(16)) / 16


def test_blind_age_values():
    assert abs(iso.blind_age(0.9, 0.95) - 8.37) < 0.01 and abs(iso.blind_age(0.9, 0.999) - 25.0) < 0.05


@pytest.mark.parametrize("b2", [0.95, 0.999])
def test_the_checkpoint_gives_the_age_of_the_spike(b2):
    # 100 sigma, because at b2 = 0.999 a smaller spike leaves too little in v to pass MIN_EXCESS.
    sim, g2 = _sim(100.0, b2, 24), _fresh()
    for age in (0, 2, 4, 8, 16, 24):
        assert abs(iso.date(*sim[age][:2], g2, B1, b2) - age) < 1


def test_a_healthy_state_gets_no_date_even_when_gradients_shrink():
    # The fresh gradients are 40% smaller than those m and v remember: both show an excess of about 0.7, and no spike.
    m, v, _ = _sim(0.0, 0.95, 8)[8]
    g2 = 0.6 * _fresh()
    assert min(iso.excess(m, v, g2, B1)) > 0.5
    assert math.isnan(iso.date(m, v, g2, B1, 0.95))
    assert not math.isnan(iso.date(m, v, g2, B1, 0.95, min_excess=0))  # what the threshold is there to stop


def test_a_small_spike_is_dated_while_fresh_and_then_not_at_all():
    sim, g2 = _sim(10.0, 0.95, 16), _fresh()
    assert abs(iso.date(*sim[0][:2], g2, B1, 0.95)) < 1 and abs(iso.date(*sim[2][:2], g2, B1, 0.95) - 2) < 1
    assert all(math.isnan(iso.date(*sim[t][:2], g2, B1, 0.95)) for t in (12, 16))


@pytest.mark.parametrize("b2", [0.95, 0.999])
def test_the_blind_step_does_not_depend_on_the_dose(b2):
    star = iso.blind_age(B1, b2)
    for z in (10.0, 100.0, 1000.0):
        r = [float((m[HIT] ** 2).sum() / v[HIT].sum()) / iso.kappa(B1) for m, v, _ in _sim(z, b2, math.ceil(star) + 4)]
        first = next(t for t in range(1, len(r)) if r[t] < 1 <= r[t - 1])
        assert abs(first - star) < 2, (z, first, star)


def test_shock_null_cleans_v_and_fails_at_the_blind_step():
    clean, spiked = _sim(0.0, 0.95, 8), _sim(100.0, 0.95, 8)

    def err(age, v):
        return float((v - clean[age][1])[HIT].abs().mean() / clean[age][1][HIT].mean())

    m, v, _ = spiked[0]
    assert err(0, iso.shock_null(m, v, 0, B1, 0.95)) < 0.3 * err(0, v)
    m, v, _ = spiked[8]  # 0.4 steps from the pole
    assert err(8, iso.shock_null(m, v, 8, B1, 0.95)) > err(0, iso.shock_null(*spiked[0][:2], 0, B1, 0.95))


def test_weight_push_is_readable_from_the_checkpoint():
    clean, spiked = _sim(0.0, 0.95, 4), _sim(50.0, 0.95, 4)
    want = float((spiked[4][2] - clean[4][2])[HIT].mean())
    got = float(iso.weight_push(spiked[4][0], torch.ones(N, dtype=torch.float64), 4, B1, 0.95)[HIT].mean())
    assert abs(got / want - 1) < 0.25
