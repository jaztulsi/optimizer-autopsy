"""CPU checks for the module-level 2^3 factorial (research/autopsy/module2x3.py) and the name set on undo.undo."""

import copy
import json
from pathlib import Path

import pytest
import torch

from research.autopsy import module2x3, mve, undo
from research.model.nanogpt import GPT, GPTConfig

B1, B2 = 0.9, 0.95


def _gpt_opt():
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=8, vocab_size=16, n_layer=2, n_head=2, n_embd=16, bias=True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(B1, B2))
    x = torch.randint(0, 16, (4, 8))
    model(x, x)[1].backward()
    opt.step()
    return model, opt


def _moments(model, opt):
    st = {n: opt.state[p] for n, p in model.named_parameters()}
    return {n: (s["exp_avg"].clone(), s["exp_avg_sq"].clone()) for n, s in st.items()}


def _undone(model, opt, names=...):
    """Moments after undoing one fixed log at step 6 on copies; `...` = the call without `names`."""
    model, opt = copy.deepcopy((model, opt))
    torch.manual_seed(1)
    log = {
        4: {n: (1e-2 * torch.randn_like(p).double(), 1e-4 * torch.rand_like(p).double())
            for n, p in model.named_parameters()}
    }  # fmt: skip
    undo.undo(model, opt, log, 6, "mv", **({} if names is ... else {"names": names}))
    return _moments(model, opt), log


def test_default_undo_is_unchanged_and_matches_the_formula():
    model, opt = _gpt_opt()
    before = _moments(model, opt)
    default, log = _undone(model, opt)
    for name, (m, v) in before.items():
        dm, dv = log[4][name]
        assert torch.equal(default[name][0], (m.double() - (1 - B1) * B1 * dm).to(m.dtype))
        assert torch.equal(default[name][1], (v.double() - (1 - B2) * B2 * dv).clamp_min(0).to(v.dtype))
    named_all, _ = _undone(model, opt, set(before))
    assert all(torch.equal(default[n][i], named_all[n][i]) for n in before for i in (0, 1))


def test_group_names():
    model, _ = _gpt_opt()
    got = {}
    for n, _p in model.named_parameters():
        got.setdefault(module2x3.group_of(n), set()).add(n)
    blocks = [f"transformer.h.{i}." for i in range(2)]
    wb = ("weight", "bias")
    assert got["qkv"] == {f"{b}attn.c_attn.{p}" for b in blocks for p in wb}
    assert got["mlp"] == {f"{b}mlp.{c}.{p}" for b in blocks for c in ("c_fc", "c_proj") for p in wb}
    assert got["ln"] == {f"{b}{ln}.{p}" for b in blocks for ln in ("ln_1", "ln_2") for p in wb} | {
        f"transformer.ln_f.{p}" for p in wb
    }
    rest = {"transformer.wte.weight", "transformer.wpe.weight"}
    assert got[None] == rest | {f"{b}attn.c_proj.{p}" for b in blocks for p in wb}


def test_all_groups_undone_equals_the_full_undo_on_those_groups_and_keeps_b0_elsewhere():
    model, opt = _gpt_opt()
    b0 = _moments(model, opt)
    full, _ = _undone(model, opt)
    hybrid, _ = _undone(model, opt, module2x3.UndoneGroups(module2x3.GROUPS))
    for name in b0:
        want = full if module2x3.group_of(name) else b0
        assert torch.equal(hybrid[name][0], want[name][0]) and torch.equal(hybrid[name][1], want[name][1])


def test_battery_end_to_end_on_a_tiny_gpt(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for split in ("train", "val"):
        np.random.default_rng(0).integers(0, 16, size=8000, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    cfg = {
        "seed": 0,
        "model": {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 8, "vocab_size": 16, "dropout": 0.0,
                  "bias": False},
        "optim": {"lr": 3e-3, "weight_decay": 0.1, "betas": [B1, B2], "grad_clip": 1.0},
        "train": {"batch_size": 4, "grad_accum": 1, "max_steps": 70},
    }  # fmt: skip
    (tmp_path / "cfg.yaml").write_text(json.dumps(cfg))  # JSON is valid YAML
    out = tmp_path / "out"
    argv = ["--config", str(tmp_path / "cfg.yaml"), "--kind", "corrupt_batch", "--inject-step", "3"]
    argv += ["--battery", "module2x3", "--placebo", "2", "--placebo-channels", "w", "--horizons", "2,60"]
    argv += ["--data-dir", str(tmp_path), "--out", str(out), "--skip-preflight"]

    mve.main(argv)
    path = next(out.glob("*.json"))
    res = json.loads(path.read_text())
    br = res["branches"]
    assert set(br) == set(mve.expected_branches(mve.parser().parse_args(argv)))
    assert len(module2x3.arm_names([30.0], [0])) == 9  # Px30, its full undo, seven hybrids
    assert res["horizons"] == [4, 62]  # stops 60 steps after the spike, not at max_steps
    assert all(len(b["train_losses"]) == 60 for b in br.values())
    assert len(br["B*"]["ratio"]) == len(br["B0"]["ratio"]) == 60 and br["B*"]["ratio"] != br["B0"]["ratio"]
    assert not any("ratio" in b for n, b in br.items() if n not in ("B*", "B0"))
    assert br["Pl_0"]["val"] == br["B*"]["val"]
    # the swaps reach the run: the hybrids are not copies of Px30 or of each other
    losses = {tuple(br[f"Px30|G{b}@0"]["train_losses"]) for b in ("000", "011", "101", "110")}
    assert len(losses | {tuple(br["Px30"]["train_losses"])}) > 1

    want = br.pop("Px30|G000@0")["val"]  # br is res["branches"]: the pop drops the arm from res too
    path.write_text(json.dumps(res))
    mve.main(argv)  # resume reruns B0 for its log and only the missing arm
    again = json.loads(path.read_text())["branches"]["Px30|G000@0"]
    assert again["val"] == want


def _runner(work):
    """The module runner loaded on top of Runner A, writing under `work`: one call is one Kaggle session."""
    import importlib.util

    root = Path(__file__).resolve().parents[2] / "notebooks"
    spec = importlib.util.spec_from_file_location("k2x3", root / "kaggle_module_2x3.py")
    runner = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as m:
        m.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Runner A sets these at import; undone after the test
        m.setenv("WANDB_MODE", "disabled")
        spec.loader.exec_module(runner)
        a = runner.load_runner_a(root / "kaggle_11m_final_batch.py")
    a.WORK, a.RES, a.ZIP = str(work), f"{work}/res", f"{work}/res.zip"
    return a


def _fake_gate_processes(a, monkeypatch, passes, forks):
    """Runner A's own gate(), with its subprocesses faked: `compare` writes summary.json."""

    def sh(cmd, **kw):
        Path(f"{a.RES}/gate").mkdir(parents=True, exist_ok=True)
        if "compare" in cmd:
            Path(f"{a.RES}/gate/summary.json").write_text(json.dumps({"PASS": passes}))

    class Fork:
        def __init__(self, cmd, **kw):
            forks.append(cmd)

        def wait(self):
            return 0

    monkeypatch.setattr(a, "sh", sh)
    monkeypatch.setattr(a.subprocess, "Popen", Fork)


def test_runner_jobs_and_command(tmp_path, monkeypatch):
    a = _runner(tmp_path)
    _fake_gate_processes(a, monkeypatch, True, [])
    a.gate(2)
    jobs = a.jobs()
    assert [j[0] for j in jobs] == [f"{k}_s{s}" for k in ("M2x3", "ECHO") for s in range(1, 8)]
    _, cfg, keep, args = jobs[0]
    argv = a.command(cfg, keep, args, str(tmp_path / "job"))[3:]
    parsed = mve.parser().parse_args(argv)
    assert parsed.battery == "module2x3" and parsed.horizons == [20, 100, 300] and parsed.plant_coefs == [30.0]
    assert parsed.seed == 1 and parsed.inject_step == 1000
    _, cfg, keep, args = jobs[7]  # seed 1's echo job
    echo = mve.parser().parse_args(a.command(cfg, keep, args, str(tmp_path / "echo"))[3:])
    assert echo.battery == "echo" and echo.kind is None and echo.echo_arms == ["none"] and echo.echo_steps == 60
    assert echo.echo_z == [30.0, 300.0, 3000.0, 30000.0] and echo.inject_step == 1000
    assert echo.snap == parsed.snap and (tmp_path / "echo" / "session_gate.json").exists()


def test_every_session_runs_its_own_gate_and_each_job_names_it(tmp_path, monkeypatch):
    forks, named = [], []
    for i in (1, 2):  # the second session finds the first one's gate/summary.json, as after restore()
        a = _runner(tmp_path)
        _fake_gate_processes(a, monkeypatch, True, forks)
        a.gate(2)
        out = tmp_path / "res" / f"M2x3_s{i}"
        a.command("clip1_end2000", "module2x3", ["--seed", "1"], str(out))
        named.append(json.loads((out / "session_gate.json").read_text())["session"])
    assert len(forks) == 4  # two forks in each session
    gates = tmp_path / "res" / "gates"
    assert sorted(p.stem for p in gates.glob("*.json")) == sorted(named) and len(set(named)) == 2
    assert all(json.loads((gates / f"{s}.json").read_text())["PASS"] for s in named)


def test_a_failed_gate_is_kept_and_no_job_starts(tmp_path, monkeypatch):
    a = _runner(tmp_path)
    _fake_gate_processes(a, monkeypatch, False, [])
    with pytest.raises(SystemExit):
        a.gate(2)
    (kept,) = (tmp_path / "res" / "gates").glob("*.json")
    assert json.loads(kept.read_text())["PASS"] is False
    with pytest.raises(SystemExit):
        a.command("clip1_end2000", "echo", ["--seed", "1"], str(tmp_path / "job"))
    assert not (tmp_path / "job").exists()


def test_echo_arms_default_is_every_arm_and_none_runs_only_that_one():
    from research.autopsy import echo

    base = ["--config", "c", "--battery", "echo", "--inject-step", "3", "--echo-z", "2,6"]
    every = mve.parser().parse_args(base)
    only = mve.parser().parse_args(base + ["--echo-arms", "none"])
    assert every.echo_arms is None
    assert mve.expected_branches(every) == [echo.name(a, z, s) for a in echo.ARMS for z in (2.0, 6.0) for s in (1, -1)]
    assert mve.expected_branches(only) == [echo.name("none", z, s) for z in (2.0, 6.0) for s in (1, -1)]
    for args in (every, only):
        got = echo.branches({}, 3, args.echo_z, 4, {}, arms=args.echo_arms)
        assert list(got) == mve.expected_branches(args)


def test_echo_reuses_a_shared_snapshot_and_rejects_another_seeds(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for split in ("train", "val"):
        np.random.default_rng(0).integers(0, 16, size=8000, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    cfg = {
        "seed": 0,
        "model": {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 8, "vocab_size": 16, "dropout": 0.0,
                  "bias": False},
        "optim": {"lr": 3e-3, "weight_decay": 0.1, "betas": [B1, B2], "grad_clip": 1.0},
        "train": {"batch_size": 4, "grad_accum": 1, "max_steps": 20},
    }  # fmt: skip
    (tmp_path / "cfg.yaml").write_text(json.dumps(cfg))
    snap = tmp_path / "s1.safetensors"
    argv = ["--config", str(tmp_path / "cfg.yaml"), "--battery", "echo", "--inject-step", "3", "--echo-arms", "none"]
    argv += ["--echo-z", "30", "--echo-steps", "4", "--horizons", "4", "--snap", str(snap)]
    argv += ["--data-dir", str(tmp_path), "--skip-preflight"]
    mve.main(argv + ["--out", str(tmp_path / "a")])
    assert snap.exists()
    monkeypatch.setattr("research.harness.fork.prime_trunk", None)  # a second run may not train the trunk
    mve.main(argv + ["--out", str(tmp_path / "b")])
    a, b = (json.loads(next((tmp_path / d).glob("*.json")).read_text())["branches"] for d in "ab")
    assert set(a) == set(b) and all(a[k]["train_losses"] == b[k]["train_losses"] for k in a)
    with pytest.raises(SystemExit):
        mve.main(argv + ["--out", str(tmp_path / "c"), "--seed", "1"])
