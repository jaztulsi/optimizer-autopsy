"""CPU checks of the stall law and the deflated step. Expected values are derived by hand, not from the code.

Run `pytest research/tests/test_muon_deflate.py` in CI or on the GPU box, not on a workstation.
"""

from __future__ import annotations

import json
import math
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from research.harness.fork import run_fork  # noqa: E402
from research.repair import muon_bench  # noqa: E402
from research.repair.muon_bench import TARGET, run, train_trunk  # noqa: E402
from research.repair.muon_deflate import (  # noqa: E402
    bulk_lift,
    is_hidden,
    muon_direction,
    newton_schulz,
)
from research.tests.test_baselines import _CFG, _data_dir, _tmpdir  # noqa: E402

M_, R_ = 96, 64
Z_STAR = 3.4445**5 / math.sqrt(R_)  # 484.9 / 8 = 60.6


def _orth(n, k, seed):
    return torch.linalg.qr(torch.randn(n, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)).Q


def _momentum(z, rank=1):
    """Healthy part: flat spectrum, Frobenius norm 1. Spike: `rank` equal directions, total norm z."""
    healthy = _orth(M_, R_, 0) @ _orth(R_, R_, 1).mT / math.sqrt(R_)
    return healthy + z / math.sqrt(rank) * _orth(M_, rank, 2) @ _orth(R_, rank, 3).mT


def _sv(X):
    return torch.linalg.svdvals(X)


def test_a_tiny_singular_value_grows_by_the_linear_coefficient_per_step():
    X = torch.diag(torch.tensor([1.0, 1e-7], dtype=torch.float64))
    assert math.isclose(float(newton_schulz(X)[1, 1]) / 1e-7, 3.4445**5, rel_tol=1e-3)


def test_healthy_momentum_is_orthogonalized_and_deflation_stays_out():
    H = _momentum(0.0)
    plain, _ = muon_direction(H, "muon")
    assert 0.6 < float(_sv(plain).min()) and float(_sv(plain).max()) < 1.3
    for mode in ("deflate", "cut"):
        d, keep = muon_direction(H, mode)
        assert torch.equal(d, plain) and keep is H


def test_spike_stalls_the_healthy_directions_and_deflation_frees_them():
    M = _momentum(4 * Z_STAR)
    assert math.isclose(bulk_lift(M), 0.25, rel_tol=0.03)  # lift = z* / z
    assert 0.2 < float(_sv(muon_direction(M, "muon")[0]).median()) < 0.3  # healthy part moves at a quarter size
    assert float(_sv(muon_direction(M, "svd")[0]).min()) > 0.999  # exact polar factor: no stall
    d, keep = muon_direction(M, "deflate")
    assert 0.6 < float(_sv(d).min()) and float(_sv(d).max()) < 1.3 and keep is M
    assert float(_sv(d - muon_direction(M, "svd")[0]).max()) < 0.4  # same directions, Newton-Schulz tolerance


def test_cut_removes_the_spike_from_the_momentum():
    d, keep = muon_direction(_momentum(4 * Z_STAR), "cut")
    assert float(keep.norm()) < 1.01  # only healthy momentum (norm 1) is left
    assert float(_sv(d)[-1]) < 1e-6  # and the spiked direction gets no update


def test_rank_one_deflation_misses_a_rank_two_spike():
    M = _momentum(4 * Z_STAR, rank=2)
    assert torch.equal(muon_direction(M, "deflate", k=1)[0], muon_direction(M, "muon")[0])  # known blind spot
    assert float(_sv(muon_direction(M, "deflate", k=2)[0]).median()) > 0.6


def test_stall_length_is_logarithmic_in_the_spike_size():
    # Half speed is reached at z = 2 z*, so the half-speed stall lasts ln(z0 / 2z*) / ln(1/beta) steps.
    beta, z0 = 0.95, 40 * Z_STAR
    t = sum(float(_sv(newton_schulz(_momentum(z0 * beta**i))).median()) < 0.48 for i in range(90))
    assert abs(t - math.log(20) / math.log(1 / beta)) <= 2


def test_zero_momentum_gives_a_zero_step():
    for mode in ("muon", "deflate", "cut"):
        assert float(muon_direction(torch.zeros(6, 4), mode)[0].abs().max()) == 0.0


def test_benchmark_on_a_tiny_gpt():
    # r = 16: z* = 121. With beta1 = 0.9 a gradient spike of c gives z of about 0.44 c, so c = 1e5 is far past it.
    with _tmpdir() as d:
        data = _data_dir(d)
        out = run(train_trunk(_CFG, data, 3, device="cpu"), data, inj=3, steps=5, c=1e5, device="cpu")
    assert min(out["B*"]["lift"]) > 1 > max(out["B0"]["lift"])
    assert out["B*_deflate"] == out["B*"]  # the fix never fires on healthy training
    assert out["deflate"]["losses"][0] == out["B0"]["losses"][0]  # the spike lands after the first loss
    assert out["deflate"]["losses"] != out["B0"]["losses"]
    assert min(out["cut"]["lift"]) > 1 and min(out["RML_undo_m"]["lift"][1:]) > 1
    assert all(math.isfinite(x) for r in out.values() for x in r["losses"])


def test_a_killed_run_resumes_to_the_same_results(monkeypatch):
    with _tmpdir() as d:
        _data_dir(d)
        with open(f"{d}/cfg.yaml", "w") as f:
            json.dump(_CFG, f)  # JSON is also YAML

        def bench(out, die_at=None, steps=4, extra=()):
            """Run main(), killed when fork number `die_at` starts. Returns how many forks finished."""
            forks = 0

            def fork(*args, **kw):
                nonlocal forks
                if forks == die_at:
                    raise KeyboardInterrupt
                losses = run_fork(*args, **kw)
                forks += 1
                return losses

            argv = f"x --cfg {d}/cfg.yaml --data {d} --out {d}/{out} --inject 3 --steps {steps}"
            monkeypatch.setattr(sys, "argv", [*argv.split(), "--c", "1e4", "1e5", "--ns-steps", "5", "3", *extra])
            monkeypatch.setattr(muon_bench, "run_fork", fork)
            try:
                muon_bench.main()
            except KeyboardInterrupt:
                pass
            return forks

        def saved(out):
            with open(f"{d}/{out}") as f:
                r = json.load(f)
            return {k: r[k] for k in ("trunks", "cells")}

        assert bench("whole.json") == 44  # per trunk: 13 arms at the first c, then 9 (the 4 clean arms are reused)
        assert [len(x) for x in saved("whole.json")["cells"].values()] == [13] * 4
        assert bench("cut.json", die_at=15) == 15
        assert [len(x) for x in saved("cut.json")["cells"].values()] == [13, 4 + 2]  # nothing finished was lost
        assert bench("cut.json", die_at=22 - 15) == 7  # killed again, between the two trunks
        assert bench("cut.json") == 22
        assert json.dumps(saved("cut.json")) == json.dumps(saved("whole.json"))
        assert bench("cut.json") == 0
        with pytest.raises(SystemExit, match="argv"):
            bench("cut.json", steps=5)  # other settings must not be mixed in
        few = ("--arms", "B*", "deflate")
        assert bench("few.json", extra=few) == 6  # per trunk: both arms at the first c, then only deflate
        assert [set(x) for x in saved("few.json")["cells"].values()] == [{"B*", "deflate"}] * 4
        assert bench("few.json", extra=few) == 0


def test_only_hidden_matrices_use_muon():
    assert is_hidden(TARGET, torch.zeros(2, 2))
    assert not is_hidden("transformer.wte.weight", torch.zeros(2, 2))
    assert not is_hidden("transformer.h.0.ln_1.weight", torch.zeros(2))
