"""autopsy/h2h_seeds.py on a 1-layer, 16-dim GPT, on the CPU: the short cut must equal head_to_head.py bit for bit, a
killed run must resume to the same numbers, and the scoring rule must need every cell. Nothing here says which arm wins
on a real model."""

import json
import os
import shutil
import sys
from functools import partial

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from research.autopsy import h2h_seeds as hs  # noqa: E402
from research.autopsy import head_to_head as h2h  # noqa: E402
from research.tests.test_baselines import _CFG, _data_dir, _tmpdir  # noqa: E402

KW = dict(injects=(40, 60), doses=(10.0,), steps=30, device="cpu")


def _run(data, res, save=lambda: None):
    torch.manual_seed(0)
    hs.run(_CFG, data, res, save, **KW)
    return res


def _new():
    return {"trunks": {}, "runs": {}}


def test_equals_head_to_head_and_resumes():
    with _tmpdir() as d:
        data = _data_dir(d)
        shutil.copy(f"{data}/train.bin", f"{data}/val.bin")
        full = _run(data, _new())
        assert len(full["runs"]) == 10

        torch.manual_seed(0)
        old = h2h.run(h2h.train_trunk(_CFG, data, 60, device="cpu"), data, 60, 30, 10.0, device="cpu")["arms"]
        assert full["runs"]["60|B*"]["losses"] == old["B*"]["losses"]
        for name in ("B0", "ZClip", "RML_undo"):
            assert full["runs"][f"60|{name}|c=10"]["losses"] == old[name]["losses"], name

        part, saves = _new(), []

        def die_after_three():
            saves.append(json.dumps(part))
            if len(saves) == 3:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _run(data, part, die_after_three)
        again = json.loads(saves[-1])  # what a killed run leaves on disk
        assert len(again["runs"]) == 3
        done = []
        _run(data, again, lambda: done.append(1))
        assert len(done) == 7 and again == full

        bad = json.loads(json.dumps(full))
        bad["trunks"]["60"] = "another trunk"
        with pytest.raises(SystemExit, match="rebuilt trunk differs at step 60"):
            _run(data, bad)
        bad = json.loads(json.dumps(full))
        bad["runs"]["40|B*_again"]["losses"][5] += 1e-7
        with pytest.raises(SystemExit, match="two clean forks from step 40 differ"):
            _run(data, bad)


def test_command_line_saves_resumes_and_scores(monkeypatch, capsys):
    """Through main(), as next_batch.sh calls it, with the short trunk and forks of KW."""
    monkeypatch.setattr(hs, "run", partial(hs.run, **KW))
    monkeypatch.setattr(hs, "score", partial(hs.score, injects=KW["injects"], doses=KW["doses"]))
    real_fork = hs.run_fork
    with _tmpdir() as d:
        _data_dir(d)
        shutil.copy(f"{d}/train.bin", f"{d}/val.bin")
        with open(f"{d}/cfg.yaml", "w") as f:
            json.dump(_CFG, f)  # JSON is also YAML

        def seed(s, out, die_at=None):
            """One seed, killed when fork number `die_at` starts. Returns how many forks finished."""
            forks = 0

            def fork(*args, **kw):
                nonlocal forks
                if forks == die_at:
                    raise KeyboardInterrupt
                losses = real_fork(*args, **kw)
                forks += 1
                return losses

            monkeypatch.setattr(hs, "run_fork", fork)
            monkeypatch.setattr(sys, "argv", f"x --cfg {d}/cfg.yaml --data {d} --seed {s} --out {d}/{out}".split())
            try:
                hs.main()
            except KeyboardInterrupt:
                pass
            return forks

        def saved(out):
            with open(f"{d}/{out}") as f:
                r = json.load(f)
            return r["trunks"], r["runs"]

        assert seed(1, "s1.json") == 10 and seed(2, "s2.json") == 10
        assert saved("s1.json")[0] != saved("s2.json")[0]  # --seed reaches the trunk
        assert seed(1, "cut.json", die_at=4) == 4 and len(saved("cut.json")[1]) == 4  # nothing finished was lost
        assert seed(1, "cut.json") == 6 and saved("cut.json") == saved("s1.json")
        assert seed(1, "cut.json") == 0
        with pytest.raises(SystemExit, match="cfg"):
            seed(2, "cut.json")  # another seed must not be mixed in

        monkeypatch.setattr(sys, "argv", ["x", "--score", f"{d}/s1.json", f"{d}/s2.json"])
        hs.main()
        assert "seeds [1, 2]; RML undo beats: {'B0': False, 'ZClip': False}" in capsys.readouterr().out


def _fake(seed, rml, zclip=1.0, inj2_rml=None):
    runs = {}
    for inj in hs.INJECTS:
        for c in hs.DOSES:
            mine = inj2_rml if inj2_rml is not None and inj == 1800 else rml
            for name, loss in (("B0", 2.0), ("ZClip", zclip), ("RML_undo", mine)):
                runs[hs.key(inj, name, c)] = {"losses": [loss + 0.01 * seed], "val": loss}
    return {"stamp": {"cfg": {"seed": seed}}, "runs": runs}


def test_score_needs_every_cell():
    seeds = range(1, 8)
    assert hs.score([_fake(s, 0.5) for s in seeds]) == {"B0": True, "ZClip": True}
    assert hs.score([_fake(s, 0.5, inj2_rml=1.5) for s in seeds]) == {"B0": True, "ZClip": False}
    assert hs.score([_fake(s, 0.5) for s in range(1, 6)]) == {"B0": False, "ZClip": False}  # 5 seeds: p = 1/32
    assert hs.score([_fake(s, 0.5, zclip=float("nan") if s == 3 else 1.0) for s in seeds])["ZClip"] is False
    with pytest.raises(SystemExit, match="a seed appears twice"):
        hs.score([_fake(1, 0.5), _fake(1, 0.5)])
