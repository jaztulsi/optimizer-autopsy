"""The comparison of autopsy/head_to_head.py on a 1-layer, 16-dim GPT, on the CPU. It checks that the arms are wired and
that replay is bitwise. Which arm wins at this size says nothing about a real model, so no ranking is asserted.
`pytest -s` prints the table."""

import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from research.autopsy import head_to_head as h2h  # noqa: E402
from research.tests.test_baselines import _CFG, _data_dir, _tmpdir  # noqa: E402

INJ, STEPS = 60, 30


@pytest.fixture(scope="module")
def results():
    with _tmpdir() as d:
        data = _data_dir(d)
        torch.manual_seed(0)
        trunk = h2h.train_trunk(_CFG, data, INJ, device="cpu")
        res = {c: h2h.run(trunk, data, INJ, STEPS, c, device="cpu") for c in (10.0, 100.0)}
        again = h2h.run(trunk, data, INJ, STEPS, 100.0, device="cpu")
        peaks = {
            "lr_pulse": h2h.echo_peaks(trunk, data, "cpu"),
            "flip": h2h.echo_peaks(trunk, data, "cpu", eps=0.0, flip=True),
        }
    for c, r in res.items():
        print(f"\nc={c:g}")
        h2h.show(r)
    print("echo peaks", peaks)
    return res, again, peaks


def test_forks_replay_bitwise(results):
    res, again, _ = results
    assert all(r["gate"] == 0.0 for r in res.values())
    assert {n: r["losses"] for n, r in again["arms"].items()} == {n: r["losses"] for n, r in res[100.0]["arms"].items()}


def test_every_arm_meets_the_spike_and_acts(results):
    for r in results[0].values():
        b0 = r["arms"]["B0"]["losses"]
        for name, arm in r["arms"].items():
            assert all(math.isfinite(x) for x in arm["losses"]), name
            assert arm["losses"][0] == b0[0]  # the spike lands after the first loss
            assert name == "B0" or arm["losses"] != b0, name


def test_the_clean_twin_gets_no_date_and_a_fresh_spike_does(results):
    for r in results[0].values():
        assert all(math.isnan(x) for x in r["arms"]["B*"]["date"].values())
        assert all(abs(r["arms"]["B0"]["date"][t] - t) < 1 for t in (0, 2, 4))


def test_undo_and_shock_null_clean_v(results):
    arms = results[0][100.0]["arms"]
    v = {n: next(iter(r["dist"].values()))[2] for n, r in arms.items()}  # v error one step after the repair
    assert v["RML_undo"] < 0.1 * v["B0"] and v["shock_null"] < 0.3 * v["B0"]


def test_echo_is_measured_for_every_pulse(results):
    assert all(set(x) == set(h2h.PULSES) for x in results[2].values())
