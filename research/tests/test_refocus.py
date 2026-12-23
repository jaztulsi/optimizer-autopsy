"""Checks for research/autopsy/refocus.py. The first group tests the closed forms on the linear model, including the
settings where no echo may appear. The last test runs the four arms on a 1-layer GPT through the repo's own fork
harness, on the CPU.

    python -m pytest research/tests/test_refocus.py -q      # from the repo root, in CI or on the GPU box
"""

import numpy as np
import pytest

from research.autopsy import refocus as rf

B1 = 0.9
OMEGA = np.linspace(0.2, 1.4, 401)
KICK = np.sin(np.pi * (OMEGA - 0.2) / 1.2)  # KICK**2 is a Hann window, so the free signal fades smoothly
E = rf.mode_e(OMEGA, B1)
STEPS = 60


def _peak(sig, p):
    return p + 1 + int(np.abs(sig[p + 1 :]).argmax())


def test_free_ringing_matches_closed_form():
    t = np.arange(STEPS + 1)[:, None]
    want = -(1 - B1) * KICK * B1 ** ((t - 1) / 2) * np.sin(OMEGA * t) / np.sin(OMEGA)
    np.testing.assert_allclose(rf.displacement(E, KICK, STEPS, B1), want, atol=1e-10)


def test_pulse_deviation_matches_closed_form():
    p, eps = 10, 0.5
    free = rf.displacement(E, KICK, STEPS, B1)
    s = eps * (free[p + 1] - free[p])
    k = np.arange(STEPS - p)[:, None]
    b = (np.cos(OMEGA) - np.sqrt(B1)) / np.sin(OMEGA)
    want = s * B1 ** (k / 2) * (np.cos(OMEGA * k) + b * np.sin(OMEGA * k))
    np.testing.assert_allclose((rf.displacement(E, KICK, STEPS, B1, p, eps) - free)[p + 1 :], want, atol=1e-10)


@pytest.mark.parametrize("p", [10, 14, 18])
def test_echo_peaks_at_twice_the_pulse_time(p):
    assert abs(_peak(rf.model_echo(E, KICK, STEPS, B1, p, 1.0), p) - (2 * p + 1)) <= 1


def test_echo_height_decays_like_beta1_to_the_p():
    # The free signal is gone by then; the echo still measures how fast single modes forget, which is ln(beta1).
    top = {p: np.abs(rf.model_echo(E, KICK, STEPS, B1, p, 1.0)[2 * p - 1 : 2 * p + 4]).max() for p in (10, 18)}
    assert abs(np.log(top[18] / top[10]) / 8 - np.log(B1)) < 0.02
    free = np.abs(rf.displacement(E, KICK, STEPS, B1) @ KICK)
    assert top[18] > 3 * free[35:40].max()


def test_no_echo_without_its_ingredients():
    assert not rf.model_echo(E, KICK, STEPS, B1, 14, 0.0).any()  # no pulse
    assert not rf.model_echo(E, 0 * KICK, STEPS, B1, 14, 1.0).any()  # no kick
    one = rf.mode_e(np.array([0.8]), B1)  # one mode: nothing to line up, so the response is largest at once
    assert _peak(rf.model_echo(one, np.ones(1), STEPS, B1, 14, 1.0), 14) == 15
    flat = np.linspace(0.05, 0.9, 401)  # beta1 = 0: no mode rings
    assert _peak(rf.model_echo(flat, KICK, STEPS, 0.0, 14, 1.0), 14) == 15


def test_momentum_flip_gathers_the_damage_into_one_direction():
    p = 14
    flipped = rf.coherence(rf.displacement(E, KICK, STEPS, B1, p, flip=True), KICK)
    free = rf.coherence(rf.displacement(E, KICK, STEPS, B1), KICK)
    near = slice(2 * p - 4, 2 * p + 5)
    assert flipped[near].max() > 0.5 > 0.2 > free[near].max()


def test_four_arms_on_the_real_loop():
    from research.harness.fork import fork_determinism_gate
    from research.harness.snapshot import capture
    from research.harness.trunk import train_forward
    from research.tests.test_baselines import _CFG, _data_dir, _fresh, _tmpdir

    with _tmpdir() as d:
        data = _data_dir(d)
        model, opt = _fresh()
        train_forward(model, opt, _CFG, data, 0, 3, "cpu")
        snap = capture(model, opt, step=3)
        assert fork_determinism_gate(_CFG, data, snap, 8, device="cpu", seed=False) == 0.0

        def echo(**kw):
            return rf.run_echo(_CFG, data, snap, p=2, steps=8, device="cpu", **kw)

        for off in (echo(eps=0.0), echo(size=0.0)):  # an ingredient is missing: bitwise zero, not just small
            assert not any(off["echo_along"]) and not any(off["echo_loss"])
        on = echo()
        assert not any(on["echo_along"][:2])  # causal: nothing before the pulse
        assert any(on["echo_along"][2:]) and any(on["free_along"])
        assert any(echo(eps=0.0, flip=True)["echo_along"][2:])
