"""CPU checks for research/autopsy: the chaos-floor placebo, RML-sel / cooldown edits, branch bookkeeping, report."""

import json

import pytest
import torch

from research.analysis.stats import _diffs
from research.autopsy import probation, report, undo
from research.autopsy.mve import _resume_mismatch, expected_branches, parser
from research.autopsy.probes import data_order, dose_meter, nudge_ulp, ulp_placebo


def _model_opt():
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    model(torch.randn(4, 8)).square().mean().backward()
    opt.step()
    return model, opt


def test_nudge_ulp_moves_every_element_one_ulp_deterministically():
    t = torch.randn(1000)
    a, b, c = t.clone(), t.clone(), t.clone()
    nudge_ulp([a], seed=1), nudge_ulp([b], seed=1), nudge_ulp([c], seed=2)
    assert torch.equal(a, b) and not torch.equal(a, c)
    up = torch.nextafter(t, torch.full_like(t, float("inf")))
    down = torch.nextafter(t, torch.full_like(t, -float("inf")))
    assert bool(((a == up) | (a == down)).all()) and bool((a != t).all())


def _log(model, scale):
    return {
        5: {
            n: (scale * torch.randn_like(p).double(), scale * torch.rand_like(p).double())
            for n, p in model.named_parameters()
        }
    }


def test_dose_meter_logs_xbar_and_hit_support_quantiles_read_only():
    import numpy as np  # pinned in research/requirements.txt; a skip here would hide a broken meter

    b2, c = 0.95, 2.0
    model = torch.nn.Linear(5, 2, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, b2))
    model(torch.ones(1, 5)).sum().backward()
    opt.step()
    st = opt.state[model.weight]
    st["exp_avg_sq"].fill_(0.25)
    G = torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.0], [5.0, 6.0, 7.0, 8.0, 0.0]])  # last column is off the hit support
    out = {}
    hook = dose_meter({7: {"weight": G}}, c, out)
    assert hook(6, {"model": model, "opt": opt}) is None and out == {}  # not a window step: nothing written

    model.weight.grad = G.clone()
    w0, v0 = model.weight.detach().clone(), st["exp_avg_sq"].clone()
    after = hook(7, {"model": model, "opt": opt})
    assert torch.equal(model.weight, w0) and torch.equal(st["exp_avg_sq"], v0) and torch.equal(model.weight.grad, G)
    opt.step()
    after()

    x = (1 - b2) * (c * G) ** 2 / 0.25
    u = (model.weight.detach() - w0).abs()
    assert abs(out["xbar"] - float((u * x).sum() / u.sum())) < 1e-5 * out["xbar"]
    want = np.quantile(x[:, :4].flatten().numpy(), (0.1, 0.5, 0.9))  # the zero column is excluded
    assert np.allclose([out["x_q10"], out["x_q50"], out["x_q90"]], want, rtol=1e-6) and out["x_q10"] > 0


def test_undo_v_top_edits_only_the_top_fraction():
    model, opt = _model_opt()
    v0 = {n: opt.state[p]["exp_avg_sq"].clone() for n, p in model.named_parameters()}
    for p in model.parameters():  # inflate v by the logged contribution so the undo has something to remove
        opt.state[p]["exp_avg_sq"] += 1.0
    log = _log(model, 1.0)
    frac = undo.undo_v_top(model, opt, log, at_step=6, frac=0.1)
    n_all = sum(p.numel() for p in model.parameters())
    changed = sum(int((opt.state[p]["exp_avg_sq"] != v0[n] + 1.0).sum()) for n, p in model.named_parameters())
    assert changed == round(frac * n_all) and 0 < frac <= 0.1 + 1 / n_all


def test_cooldown_is_identity_without_inflation_and_shrinks_with_it():
    # cfg lr 2e-3 != the optimizer's 1e-3: the cooldown must scale the scheduled LR, not the group's current one
    for scale, shrink in ((0.0, False), (1.0, True)):
        model, opt = _model_opt()
        pre = undo.as_cooldown_pre_step(_log(model, scale), 6, "v", {})
        pre(6, {"model": model, "opt": opt, "cfg": {"optim": {"lr": 2e-3}}})
        lr = opt.param_groups[0]["lr"]
        assert 0 < lr < 2e-3 if shrink else lr == 2e-3


def test_cooldown_lr_stays_finite_when_v_plus_dv_goes_negative():
    # A coordinate the clean batch hit and the spike did not: dv < 0 and v ~ 0, so v + dv can round below 0
    model, opt = _model_opt()
    log = {5: {n: (torch.zeros_like(p).double(), -torch.ones_like(p).double()) for n, p in model.named_parameters()}}
    pre, ctx = undo.as_cooldown_pre_step(log, 6, "v", {}), {"model": model, "opt": opt, "cfg": {"optim": {"lr": 2e-3}}}
    pre(6, ctx)
    for p in model.parameters():
        opt.state[p]["exp_avg_sq"].zero_()
    pre(7, ctx)
    assert opt.param_groups[0]["lr"] == 2e-3


def test_grad_norm_clip_off_leaves_an_overflowed_gradient_intact():
    from research.harness.trunk import _grad_norm

    p, q = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    p.grad, q.grad = torch.tensor([float("inf"), 1.0]), torch.tensor([3.0, 4.0])
    assert _grad_norm(iter([p, q]), 0.0) == float("inf")  # a generator, as the trunk passes
    assert p.grad[1] == 1.0 and q.grad.tolist() == [3.0, 4.0]
    assert _grad_norm([q], None) == 5.0 and q.grad.tolist() == [3.0, 4.0]
    assert _grad_norm([q], 2.5) == 5.0 and float(q.grad.norm()) == pytest.approx(2.5, rel=1e-4)


def test_battery_records_a_runtime_error_but_raises_a_coding_bug(monkeypatch):
    from research.harness import fork

    def raises(exc):
        def run_branch(*args, **kwargs):
            raise exc

        return run_branch

    branches = {"B0": fork.Branch("B0", None, {})}
    monkeypatch.setattr(fork, "run_branch", raises(RuntimeError("NaN kernel")))
    res = fork.run_cheap_battery(None, {}, branches, 1, device="cpu", seed=False)
    assert res["B0"]["survival"] == 0 and "NaN kernel" in res["B0"]["error"]
    monkeypatch.setattr(fork, "run_branch", raises(KeyError("typo")))
    with pytest.raises(KeyError):
        fork.run_cheap_battery(None, {}, branches, 1, device="cpu", seed=False)


def test_expected_branches_count_placebo_dose_and_cooldown_arms():
    base = ["--config", "x", "--inject-step", "160", "--taus", "0", "--c2-taus", "0", "--dts", "8"]
    extra = ["--placebo", "8", "--plant-coefs", "1,10", "--dose-taus", "0"]
    cb = expected_branches(parser().parse_args(base + ["--kind", "corrupt_batch"] + extra))
    lr = expected_branches(parser().parse_args(base + ["--kind", "lr_bump"] + extra))
    assert len(cb) == 2 + 1 + 2 + 1 + 16 + (2 + 6) + 2 * 5 and "Px10|cool@0" in cb and "Pl_0" in cb
    assert len(lr) == 2 + 1 + 2 + 1 + 16  # no G for lr_bump -> no planted/dose arms
    n = {
        k: len(expected_branches(parser().parse_args(base + ["--kind", k, "--fault-bit", "29"] + extra)))
        for k in ("sdc_grad", "v_bitflip", "m_bitflip")
    }
    # a moment flip leaves g alone: no G, so no planted arms, and no U_mv@0 / U_m@0 / U_v@0 (each is bitwise B0)
    assert n["v_bitflip"] == n["m_bitflip"] == len(lr) - 3
    assert n["sdc_grad"] == len(cb)  # a gradient flip is a G, planted like corrupt_batch's
    top = expected_branches(parser().parse_args(base + ["--kind", "sdc_grad", "--fault-bit", "30"] + extra))
    assert len(top) == len(lr)  # ... except at bit 30, which zeroes the step on a GPU: G = -g*, nothing to plant


def test_parity_primed_at_fork_start_flags_a_v_flip_on_the_first_step():
    # The fork's first step is the fault step: unprimed, parity_residual has no previous m, v and the flip reads clean.
    from research.autopsy.faults import parity_residual, v_bitflip
    from research.autopsy.mve import _parity_summary, _prime_parity
    from research.harness.fork import compose

    for flip, primed in ((True, True), (True, False), (False, True)):
        model, opt = _model_opt()
        for p in model.parameters():
            p.grad = None  # a freshly restored fork
        pr = {}
        par = parity_residual(pr)
        flip_hook = v_bitflip({}, 1, 1, target="weight")[0] if flip else None
        pre = compose(_prime_parity(par, 1) if primed else None, flip_hook)
        if pre:
            pre(1, {"model": model, "opt": opt})
        assert all(p.grad is None for p in model.parameters())  # priming leaves no grads behind
        model(torch.randn(4, 8)).square().mean().backward()
        opt.step()
        par(1, {"model": model, "opt": opt})
        if not primed:
            assert pr == {}  # the gap the priming closes
            continue
        assert pr[1]["m"] < 1e-4 and (pr[1]["v"] > 1.0) == flip  # honest steps sit at fp32 rounding
    s = _parity_summary({0: {"m": 1, "v": 2}, 5: {"m": 3, "v": 4}, 20: {"m": 5, "v": 6}}, inject=5)
    assert s == {"window": {"5": {"m": 3, "v": 4}}, "max_outside": {"m": 5, "v": 6}}


def test_opt_placebo_moves_every_moment_one_ulp_and_keeps_v_nonnegative():
    model, opt = _model_opt()
    params = list(model.parameters())
    opt.state[params[0]]["exp_avg_sq"][0, 0] = 0.0  # nudged down it would go negative
    m0 = [opt.state[p]["exp_avg"].clone() for p in params]
    v0 = [opt.state[p]["exp_avg_sq"].clone() for p in params]
    w0 = [p.detach().clone() for p in params]
    hook = ulp_placebo(3, at=7, channel="opt")
    hook(6, {"model": model, "opt": opt})
    assert all(torch.equal(opt.state[p]["exp_avg"], m) for p, m in zip(params, m0))  # other steps: no-op
    hook(7, {"model": model, "opt": opt})
    for p, m, v, w in zip(params, m0, v0, w0):
        m1, v1 = opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]
        up = torch.nextafter(m, torch.full_like(m, float("inf")))
        down = torch.nextafter(m, torch.full_like(m, -float("inf")))
        assert bool(((m1 == up) | (m1 == down)).all()) and torch.equal(p.detach(), w)
        assert bool((v1 >= 0).all()) and bool((v1[v > 0] != v[v > 0]).all())
    with pytest.raises(ValueError):
        ulp_placebo(0, 7, "m")  # a typo must not silently fall through to the gradient channel


def test_data_order_replays_the_same_slots_in_a_new_order(monkeypatch):
    from research.data import prepare

    monkeypatch.setattr(prepare, "get_batch", lambda split, step, batch, block, data_dir, device: step)
    model, _ = _model_opt()
    cfg = {"train": {"batch_size": 2, "max_steps": 20}, "model": {"block_size": 4}}
    orders = []
    for seed in (0, 1):
        hook, seen = data_order(seed, 10, cfg, "unused"), []
        for step in range(10, 20):
            ctx = {"model": model, "batch": None}
            hook(step, ctx)
            seen.append(ctx["batch"])
        orders.append(seen)
    assert sorted(orders[0]) == list(range(10, 20)) and orders[0] != orders[1]
    with pytest.raises(NotImplementedError):
        data_order(0, 10, {**cfg, "train": {**cfg["train"], "grad_accum": 2}}, "unused")


def test_chaos_battery_runs_only_bstar_zero_pert_placebos_and_data_forks():
    argv = ["--config", "x", "--inject-step", "160", "--battery", "chaos", "--placebo", "4"]
    names = expected_branches(parser().parse_args(argv + ["--placebo-channels", "w,g,opt", "--data-forks", "2"]))
    assert names[:2] == ["B*", "Pl_0"] and len(names) == 2 + 3 * 4 + 2
    assert "B0" not in names and "Pl_opt#3" in names and "Dord#1" in names


def test_report_zero_pert_check_borrowed_floor_and_release_rows(tmp_path):
    cfg = {"seed": 0, "optim": {"betas": [0.9, 0.95]}}
    chaos = ["mve", "--config", "x", "--inject-step", "10", "--battery", "chaos", "--placebo", "3"]
    spike = ["mve", "--config", "x", "--kind", "corrupt_batch", "--inject-step", "10", "--c2-taus", "0"]

    def run(argv, vals):
        branches = {n: {"val": {"99": x}, "survival": 1} for n, x in vals.items()}
        return {"stamp": {"argv": argv, "cfg": cfg}, "horizons": [99], "branches": branches}

    pl = {"B*": 2.0, "Pl_0": 2.0, "Pl_w#0": 2.1, "Pl_w#1": 1.9, "Pl_w#2": 2.0}
    json.dump(run(chaos + ["--placebo-channels", "w"], pl), open(tmp_path / "chaos.json", "w"))
    json.dump(run(spike, {"B*": 2.0, "B0": 2.5}), open(tmp_path / "spike.json", "w"))
    report.main([str(tmp_path)], str(tmp_path / "out"))
    inst = json.load(open(tmp_path / "out" / "report.json"))
    sealed = json.load(open(tmp_path / "out" / "sealed.json"))
    assert inst["chaos"]["zero_pert_exact"] and inst["chaos"]["sigma_unit"]["source"] == "own"
    assert inst["spike"]["sigma_unit"]["source"] == "borrowed"  # same trunk + inject step -> chaos run's floor
    assert abs(sealed["spike"]["_d_end"]["B0"] - 5.0) < 1e-6  # D = 0.5 over sigma = 0.1
    rows = [json.loads(line) for line in open(tmp_path / "out" / "chaos_forks.jsonl")]
    assert len(rows) == 4 and {r["arm"] for r in rows} == {"zero", "w"}


def _core_result(inject, b1, vals):
    argv = ["mve", "--config", "x", "--kind", "corrupt_batch", "--inject-step", str(inject), "--taus", "0"]
    argv += ["--c2-taus", "0"]
    branches = {n: {"val": {"99": x}, "survival": 1} for n, x in vals.items()}
    return {
        "stamp": {"argv": argv, "cfg": {"seed": 0, "optim": {"betas": [b1, 0.95]}}},
        "horizons": [99],
        "branches": branches,
    }


def test_report_beta_arms_keep_one_experiment_per_group(tmp_path):
    runs = {
        "a": _core_result(10, 0.8, {"B*": 2.0, "B0": 2.5, "U_mv@0": 2.1}),  # share 0.8
        "b": _core_result(10, 0.95, {"B*": 2.0, "B0": 2.5, "U_mv@0": 2.3}),  # share 0.4
        "c": _core_result(20, 0.95, {"B*": 2.0, "B0": 2.5, "U_mv@0": 2.0}),  # another phase: must not overwrite b
        "d": _core_result(10, 0.5, {"B*": 2.0, "B0": 2.5}),  # no undo arm, so no share: must not join a and b
    }
    for name, res in runs.items():
        json.dump(res, open(tmp_path / f"{name}.json", "w"))
    report.main([str(tmp_path)], str(tmp_path / "out"))
    arms = json.load(open(tmp_path / "out" / "sealed.json"))["_beta_arms"]
    assert list(arms) == ["corrupt_batch_w1_inj10_seed0_b2=0.95_core"]
    group = arms["corrupt_batch_w1_inj10_seed0_b2=0.95_core"]
    assert group["indirect_share_by_beta1"] == pytest.approx({"0.8": 0.8, "0.95": 0.4})
    assert group["beta1_by_indirect_share"] == [0.95, 0.8]


def test_report_refuses_two_results_with_one_name_but_allows_overlapping_roots(tmp_path):
    res = _core_result(10, 0.9, {"B*": 2.0, "B0": 2.5})
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        json.dump(res, open(tmp_path / d / "same.json", "w"))
    report.main([str(tmp_path / "a"), str(tmp_path / "a")], str(tmp_path / "out"))  # one file listed twice is fine
    with pytest.raises(SystemExit, match="share the instance name same"):
        report.main([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "out"))


def test_stats_collapses_clusters_before_counting_them():
    assert _diffs([1.0, 3.0, 5.0], [0.0, 0.0, 0.0], clusters=[1, 1, 2]).tolist() == [2.0, 5.0]
    with pytest.raises(ValueError, match="clusters"):
        _diffs([1.0, 3.0], [0.0, 0.0], clusters=[7, 7])


def test_resume_mismatch_names_what_changed():
    old = {"cfg": {"betas": [0.9, 0.95]}, "git_sha": "a", "argv": ["/box/mve.py", "--seed", "0"]}
    assert _resume_mismatch(old, {**old, "cfg": {"betas": (0.9, 0.95)}, "argv": ["mve.py", "--seed", "0"]}) == []
    assert _resume_mismatch(old, {**old, "git_sha": "b"}) == ["git_sha"]
    assert _resume_mismatch(old, {**old, "argv": ["mve.py", "--seed", "1"]}) == ["argv"]
    assert _resume_mismatch(old, {**old, "cfg": {}, "git_sha": "b"}) == ["cfg", "git_sha"]
    # same commit, different uncommitted edits (Eddie, PR #18 review); stamps from before the hash read None
    assert _resume_mismatch(old, {**old, "git_diff": "3f2a"}) == ["git_diff"]
    assert _resume_mismatch({**old, "git_diff": "3f2a"}, {**old, "git_diff": "3f2a"}) == []


def test_report_floor_and_dose_units():
    argv = [
        "mve",
        "--config",
        "x",
        "--kind",
        "corrupt_batch",
        "--inject-step",
        "10",
        "--taus",
        "0",
        "--c2-taus",
        "0",
        "--dts",
        "8",
        "--placebo",
        "3",
        "--placebo-channels",
        "w",
        "--plant-coefs",
        "10",
    ]
    v = {"B*": 2.0, "Pl_w#0": 2.1, "Pl_w#1": 1.9, "Pl_w#2": 2.0, "Px10": 2.5, "Px10|U_mv@0": 2.1}
    res = {
        "stamp": {"argv": argv, "cfg": {"seed": 0, "optim": {"betas": [0.9, 0.95]}}},
        "horizons": [99],
        "branches": {
            n: {"val": {"99": x}, "survival": 1, "metrics": {"xbar": 0.3} if n == "Px10" else {}} for n, x in v.items()
        },
    }
    inst, sealed = report._instance(res)
    assert abs(inst["sigma_chaos"]["w"]["99"] - 0.1) < 1e-9
    dose = sealed["_dose"]["10"]
    assert abs(dose["d"]["none"] - 5.0) < 1e-6 and abs(dose["indirect_share"] - 0.8) < 1e-6 and dose["xbar"] == 0.3


def test_repair_battery_times_detector_arms_at_the_rml_lag(monkeypatch):
    # Without --detector-t0 the detector-timed baselines (skip-step, rollback) silently dropped out of C-4.
    from types import SimpleNamespace

    from research.autopsy import mve
    from research.harness import fork

    seen = {}
    monkeypatch.setattr(fork, "make_branches", lambda cfg, recipe, **kw: {})
    monkeypatch.setattr(fork, "make_baseline_branches", lambda cfg, recipe, **kw: seen.update(kw) or {})
    recipe = SimpleNamespace(inject_step=160, width=1, pre_step=None)
    cfg = {"optim": {"grad_clip": 1.0, "betas": [0.9, 0.95]}}
    extra = {}
    br = mve.repair_battery(cfg, recipe, "unused", {"meta": {}}, lag=3, extra=extra)
    assert seen["detector_t0"] == 163 == undo.undo_step(160, 3) - 1  # RML acts at the top of 164
    mve.repair_battery(cfg, recipe, "unused", {"meta": {}}, lag=3, detector_t0=170)
    assert seen["detector_t0"] == 170
    # RML-2 rides the pre_opt slot with no record hook; its metrics must survive run()'s json.dump
    assert all(br[n].pre_opt_step is not None for n in ("RML2", "RML2@win"))
    assert extra["RML2"]["x_arm"] == probation.x_knee(0.9, 0.95)
    assert json.loads(json.dumps(extra["RML2@win"])) == {"x_arm": extra["RML2"]["x_arm"], "verdicts": []}
    assert not {"CWB@3", "RML-w@3"} & set(br)  # the A5 arms are opt-in
    br = mve.repair_battery(cfg, recipe, "unused", {"meta": {}}, lag=3, cwb_arms=True)
    assert all(br[n].pre_step is not None and br[n].pre_opt_step is not None for n in ("CWB@3", "RML-w@3"))
    assert not {"C3-undo@3", "Bclamp@3"} & set(br)  # the C3 arms are opt-in too
    c3 = {"vbar": {}, "null": [], "d": 4}  # d = width + lag
    br = mve.repair_battery(cfg, recipe, "unused", {"meta": {}, "c3": c3}, lag=3)
    assert br["C3-undo@3"].pre_opt_step is not None and br["Bclamp@3"].pre_step is not None
    with pytest.raises(SystemExit, match="d=4"):  # a null primed for another lag spans the wrong number of steps
        mve.repair_battery(cfg, recipe, "unused", {"meta": {}, "c3": c3}, lag=5)


def test_c3_null_steps_and_file_round_trip(tmp_path):
    import torch

    from research.autopsy import mve

    assert mve.c3_null_steps(1000) == [979, 959, 939, 919, 899, 879]  # capture.py: 6 normals, 20 apart, gap 20
    assert mve.c3_null_steps(21) == [10, 9, 8, 7, 6, 5]
    named = lambda x: {"a.weight": torch.full((2, 3), x), "b": torch.full((4,), x)}  # noqa: E731
    c3 = {"vbar": named(1.0), "null": [{"v": named(2.0 + i), "vbar": named(3.0 + i)} for i in range(3)], "d": 4}
    mve.save_c3(c3, str(tmp_path / "x.safetensors"))
    back = mve.load_c3(str(tmp_path / "x.safetensors"))
    assert back["d"] == 4 and len(back["null"]) == 3
    pairs = [(row[k][n], back["null"][i][k][n]) for i, row in enumerate(c3["null"]) for k in row for n in row[k]]
    assert len(pairs) == 12 and all(torch.equal(a, b) for a, b in pairs)
    assert all(torch.equal(back["vbar"][n], c3["vbar"][n]) for n in named(0))


def test_repair_battery_runs_brollback_k_at_matched_horizons_and_resumes(tmp_path, monkeypatch):
    # The whole driver on a 1-layer GPT: horizons line up across branches, and a resumed run still has Brollback_k.
    import numpy as np

    from research.autopsy import mve
    from research.baselines.rollback import ROLLBACK_K as K
    from research.localizer import poison
    from research.repair import operator

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for split in ("train", "val"):
        np.random.default_rng(0).integers(0, 16, size=8000, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    inj, budget, lag, wasted = K + 1, 6, 1, 2  # the detector sees step inj + lag, so inj..t0 are wasted
    cfg = {
        "seed": 0,
        "model": {
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "block_size": 8,
            "vocab_size": 16,
            "dropout": 0.0,
            "bias": False,
        },
        "optim": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "grad_clip": 1.0},
        "train": {"batch_size": 4, "grad_accum": 1, "max_steps": inj + budget},
    }
    (tmp_path / "cfg.yaml").write_text(json.dumps(cfg))  # JSON is valid YAML
    out = tmp_path / "out"
    argv = ["--config", str(tmp_path / "cfg.yaml"), "--kind", "corrupt_batch", "--inject-step", str(inj)]
    argv += ["--battery", "repair", "--lag", str(lag), "--horizons", "4"]
    argv += ["--data-dir", str(tmp_path), "--out", str(out), "--skip-preflight", "--cwb", "--c3"]

    # --c3: the real localizer runs; if this tiny model drifts too little to select, take its top-scoring group,
    # so the arm always has something to edit. `undone` records which tensors' moments the undo really changed.
    real_localize, real_apply, undone = poison.localize, operator.apply, []

    def localize(**kw):
        loc = real_localize(**kw)
        loc["selected"] = loc["selected"] or [max(loc["groups"], key=lambda g: loc["groups"][g]["score"])]
        return loc

    def apply(model, opt, loc, mode, **kw):
        def moments(k):
            return {n: opt.state[p][k].clone() for n, p in model.named_parameters()}

        before = {k: moments(k) for k in ("exp_avg", "exp_avg_sq")}
        edited = real_apply(model, opt, loc, mode, **kw)
        if mode == "undo":
            changed = [{n for n, t in moments(k).items() if not torch.equal(t, before[k][n])} for k in before]
            undone.append(({loc["groups"][g]["tensor"] for g in loc["selected"]}, *changed))
        return edited

    monkeypatch.setattr(poison, "localize", localize)
    monkeypatch.setattr(operator, "apply", apply)

    mve.main(argv)
    path = next(out.glob("*.json"))
    res = json.loads(path.read_text())
    br = res["branches"]
    assert br["B*"]["horizon_shift"] == 0
    assert br["Brollback"]["horizon_shift"] == wasted
    assert br["Brollback_k"]["horizon_shift"] == K + wasted
    assert len(br["Brollback_k"]["train_losses"]) == budget - wasted  # matched compute
    want = {str(h) for h in res["horizons"]}
    assert len(want) == 2 and all(set(br[n]["val"]) == want for n in ("B*", "Brollback", "Brollback_k"))
    assert all("verdicts" in br[n]["metrics"] for n in ("RML2", "RML2@win"))  # RML-2 ran and its log is in the JSON
    assert all(br[n]["metrics"]["a_norm"] > 0 for n in ("CWB@1", "RML-w@1"))  # --cwb: both A5 arms committed
    c3 = br["C3-undo@1"]["metrics"]  # --c3: the localizer ran on live v and the operator edited its selection
    assert c3["tau_d"] > 0 and c3["selected"] and c3["edited"] > 0
    ((want, m_changed, v_changed),) = undone  # it fired once, on both moments of the selected tensors only
    assert want and m_changed == want and v_changed == want
    assert 0 <= br["Bclamp@1"]["metrics"]["clamped_frac"] <= 1

    kept = br.pop("Brollback_k")
    path.write_text(json.dumps(res))
    mve.main(argv)  # resume: the rollback snapshot comes back from its own file
    assert json.loads(path.read_text())["branches"]["Brollback_k"]["val"] == kept["val"]

    c3_file = next(out.glob("*.c3.safetensors"))
    c3_file.rename(tmp_path / "c3.bak")
    with pytest.raises(SystemExit, match="--c3 arms"):
        mve.main(argv)
    (tmp_path / "c3.bak").rename(c3_file)
    next(out.glob("*.rollback.safetensors")).unlink()
    with pytest.raises(SystemExit, match="Brollback_k"):
        mve.main(argv)
