"""autopsy/h2h_seeds.py on a 1-layer, 16-dim GPT, on the CPU: the short cut must equal head_to_head.py bit for bit, a
killed run must resume to the same numbers, and the scoring rule must need every cell. Nothing here says which arm wins
on a real model."""

import json
import os
import shutil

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
