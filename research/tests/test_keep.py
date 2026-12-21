import json
import math

import numpy as np


def test_keep_runs_only_named_arms_with_paired_and_dose_arms(tmp_path, monkeypatch):
    # keep.py on a 1-layer GPT: exactly the named arms run, paired shrink logs its s, every Px arm is planted.
    from research.autopsy import keep, mve
    from research.baselines.rollback import ROLLBACK_K as K

    monkeypatch.setattr(mve, "repair_battery", mve.repair_battery)  # undo keep's patch after the test
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for split in ("train", "val"):
        np.random.default_rng(0).integers(0, 16, size=8000, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    inj = K + 1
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
        "train": {"batch_size": 4, "grad_accum": 1, "max_steps": inj + 6},
    }
    (tmp_path / "cfg.yaml").write_text(json.dumps(cfg))
    px = ["Px10"] + [f"Px10|{a}" for a in ("U_v@0", "U_mv@0", "Paired@0", "Bzclip", "Bspam")]
    names = ["B*", "B0", "Bvreset", "Paired@0", *px]
    argv = ["--keep", ",".join(names), "--", "--config", str(tmp_path / "cfg.yaml"), "--kind", "corrupt_batch"]
    argv += ["--inject-step", str(inj), "--width", "1", "--battery", "repair", "--lag", "1", "--horizons", "4"]
    argv += ["--data-dir", str(tmp_path), "--out", str(tmp_path / "out"), "--skip-preflight"]

    keep.main(argv)
    br = json.loads(next((tmp_path / "out").glob("*.json")).read_text())["branches"]
    assert set(br) == set(names)
    assert all(math.isfinite(x) for b in br.values() for x in b["val"].values())
    for n in ("Paired@0", "Px10|Paired@0"):
        assert br[n]["metrics"]["s_quantiles"] and 0 <= br[n]["metrics"]["v_fell"] <= 1
    last = lambda n: br[n]["val"][max(br[n]["val"], key=int)]  # noqa: E731
    assert last("Px10") != last("B*")  # the plant reached the weights
    assert last("Px10|Bzclip") != last("Px10|Bspam")  # each baseline got its own hook
