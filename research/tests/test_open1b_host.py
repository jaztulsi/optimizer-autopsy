"""CPU checks of gpu/open1b_host.py. Its parameter names against the key names of the released step_000001700
checkpoint (tests/data/open1b_step1700_keys.txt, read from the public bucket's dcp/.metadata as text, never
unpickled); its optimizer order; load_open1b on a toy DCP save of the host model; the step constants; the model's
pieces on a tiny config; and the batch stream and batch hash on toy shards written in the run's .idx format. None
of it reads OPEN-1B's data or weights. verify_batch_hash on the box is the check against the run's own batches."""

import hashlib
import json
import re
import struct
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from research.autopsy import natural_spike as ns
from research.autopsy.paired_shrink import FRESH_SLOT
from research.gpu import open1b_host as host

KEYS = (Path(__file__).parent / "data" / "open1b_step1700_keys.txt").read_text().split()
TINY = {
    "n_layers": 3,
    "d_model": 16,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 4,
    "ffn": 24,
    "vocab": 50,
    "max_seq": 16,
    "rope_theta": 1e4,
    "swa_window": 4,
    "swa_full_every": 2,
}
HP = {**ns.OPEN_1B, "lr": 1e-3}


def _tiny():
    torch.manual_seed(0)
    return host.Llama3(TINY)


def _mb(seed, rows=2, T=9):
    x = torch.randint(0, TINY["vocab"], (rows, T), generator=torch.Generator().manual_seed(seed))
    return {"input_ids": x[:, :-1], "labels": x[:, 1:]}


def _train(m, n):
    opt = host.make_opt(m, HP)
    for s in range(n):
        host.loss_fn(m, _mb(s)).backward()
        opt.step()
        opt.zero_grad()
        host.post_step(m)
    return opt


# ---- names, optimizer order, checkpoint layout ----


def test_names_are_the_released_checkpoints_keys():
    m = host.model("meta")
    got = {"model." + k for k in m.state_dict()}
    assert got == {k for k in KEYS if k.startswith("model.")} and len(got) == 340
    decay, rest = host._groups(m)
    assert (len(decay), len(rest)) == (145, 195)
    assert decay[0][0] == "embedding.output.weight" and rest[0][0] == "embedding.tok_embeddings.weight"
    state = {k for k in KEYS if k.startswith("optim.state.")}
    assert state == {f"optim.state.{i}.{s}" for i in range(340) for s in ("exp_avg", "exp_avg_sq", "step")}
    groups = [k.split(".") for k in KEYS if k.startswith("optim.param_groups.")]
    assert {g[2] for g in groups} == {"0", "1"}
    fields = {g[3] for g in groups}  # their 12 fields are torch AdamW's
    assert "params" in fields and fields <= set(host.make_opt(_tiny(), HP).state_dict()["param_groups"][0])


def test_names_follow_the_optimizers_positions():
    m = _tiny()
    opt = host.make_opt(m, HP)
    params = dict(m.named_parameters())
    assert [id(p) for g in opt.param_groups for p in g["params"]] == [id(params[n]) for n in host.names(m)]
    assert [g["weight_decay"] for g in opt.param_groups] == [HP["wd"], 0.0]
    assert host.names(m) != list(params)  # registration order is not the optimizer's: a wrong order would show
    assert all(p.dim() >= 2 and "tok_embeddings" not in n for n, p in host._groups(m)[0])


def test_load_open1b_reads_a_toy_save_of_the_host_model(tmp_path):
    import torch.distributed.checkpoint as dcp

    m = _tiny()
    opt = _train(m, 2)
    dcp.save({"model": m.state_dict(), "optim": opt.state_dict()}, checkpoint_id=str(tmp_path))
    saved = dcp.FileSystemReader(str(tmp_path)).read_metadata().state_dict_metadata

    def forms(keys):  # group fields vary with the torch version; load_open1b reads only their params
        return {re.sub(r"\.\d+\.", ".N.", k) for k in keys if ".param_groups." not in k}

    assert forms(saved) == forms(KEYS)  # the released checkpoint's key layout
    snap = ns.load_open1b(str(tmp_path), host.names(m))
    assert snap["adam_step"] == 2
    for n, p in m.named_parameters():
        assert torch.equal(snap["w"][n], p.detach())
        assert torch.equal(snap["m"][n], opt.state[p]["exp_avg"])
        assert torch.equal(snap["v"][n], opt.state[p]["exp_avg_sq"])


def test_checkpoint_paths(tmp_path, monkeypatch):
    assert host.step_dir(1700, tmp_path) / "dcp" == tmp_path / "step_000001700" / "dcp"
    ckpt = "/data/open-1b/ckpt/step_{step:09d}/dcp"  # open1b_run's --ckpt example
    assert ckpt.format(step=43700) == str(host.step_dir(43700, "/data/open-1b/ckpt") / "dcp")
    monkeypatch.delenv("OPEN1B_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="not exact"):
        host.step_dir(1700)
    monkeypatch.setenv("OPEN1B_CKPT", str(tmp_path))
    assert host.step_dir(5) == tmp_path / "step_000000005"


def test_step_constants():
    """Steps count from 0 (open-transformers tag open-1b, src/pretrain/: train/loop.py:646-650, 992-993, 1062-1067;
    train/checkpoint.py:285, 624; train/spike_protocol.py:85-92). The token counts are the released meta.json's
    consumed_tokens at steps 1700 and 1800; step 1800's spike_protocol.json records the skip at 1781."""
    assert host.SPIKES == ns.CATALOG["open-1b"]["spike_steps"] == (1781, 43736)
    assert host.consumed(0) == 0
    assert host.consumed(1700) == 6_020_923_392 and host.consumed(1800) == 6_492_782_592
    assert host.micros(0) == host.micros(1271) == 192 and host.micros(1272) == 288
    assert host.TOKENS_PER_STEP == 288 * 4 * 4096
    assert host.lr_at(0) == 0 and host.lr_at(333) == pytest.approx(host.PEAK_LR * 333 / 667)
    assert host.lr_at(667) == pytest.approx(host.PEAK_LR) and host.lr_at(1700) < host.PEAK_LR


# ---- model pieces ----


def test_post_step_refreshes_every_lsq_scale():
    m = _tiny()
    layers = [x for x in m.modules() if isinstance(x, host.LSQLinear)]
    assert len(layers) == 6 * TINY["n_layers"]
    with torch.no_grad():
        for x in layers:
            x.weight.mul_(3)  # the weights alone, so stale scales would show
    host.post_step(m)
    for x in layers:
        assert torch.allclose(x.weight_scale, 2 * x.weight.abs().mean(1) / 127**0.5)


def test_windowed_layers_do_not_see_past_the_window():
    torch.manual_seed(0)
    cos, sin = host.rope_tables(TINY)
    x = torch.randn(1, 8, TINY["d_model"])
    x2 = x.clone()
    x2[:, 0] += 1.0
    layers = [host.Attention(TINY, i) for i in range(TINY["n_layers"])]
    assert [a.window for a in layers] == [4, 0, 0]  # layer 1: every 2nd; layer 2: the last
    with torch.no_grad():
        (a, b), (c, d) = ((f(x, cos[:8], sin[:8]), f(x2, cos[:8], sin[:8])) for f in layers[:2])
    assert torch.equal(a[:, 4:], b[:, 4:]) and not torch.equal(a[:, :4], b[:, :4])
    assert not torch.equal(c[:, 4:], d[:, 4:])


def test_loss_is_cross_entropy_plus_z_loss_and_reaches_every_parameter():
    m, mb = _tiny(), _mb(0)
    loss = host.loss_fn(m, mb)
    z = m(mb["input_ids"]).float().flatten(0, 1)
    want = F.cross_entropy(z, mb["labels"].reshape(-1)) + host.Z_LOSS * z.logsumexp(-1).pow(2).mean()
    assert torch.allclose(loss, want)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(x.weight_scale.grad.abs().sum() > 0 for x in m.modules() if isinstance(x, host.LSQLinear))


# ---- the stream, on toy shards in the run's own format ----

DOCS_A = ([[1, 2, 3], [4, 5], [6, 7, 8, 9, 10], [11], [12, 13, 14, 15]], [[16, 17], [18, 19, 20, 21, 22, 23]])
DOCS_B = ([[30, 31], [32], [33, 34, 35]],)


def _source(data, name, shards, dtypes=(np.uint32, np.uint16)):
    """fetch_interval's layout: <data>/<name>/manifest.yaml with bare-stem prefixes, and .idx/.bin pairs whose .idx
    is indexed_dataset.py's (33-byte header, then token and byte offsets as int64)."""
    d = data / name
    d.mkdir(parents=True)
    man = {"name": name, "shards": []}
    for j, docs in enumerate(shards):
        dt, prefix = np.dtype(dtypes[j]), f"{name}_{j:05d}"
        code = {np.dtype(np.uint32): 9, np.dtype(np.uint16): 8}[dt]
        off = np.cumsum([0] + [len(x) for x in docs]).astype(np.int64)
        with open(d / f"{prefix}.idx", "wb") as f:
            f.write(b"MMIDIDX\0" + struct.pack("<QBqq", 1, code, len(docs), int(off[-1])))
            f.write(off.tobytes() + (off * dt.itemsize).tobytes())
        np.asarray([t for x in docs for t in x], dt).tofile(d / f"{prefix}.bin")
        man["shards"].append({"prefix": prefix, "num_documents": len(docs), "token_count": int(off[-1])})
    (d / "manifest.yaml").write_text(yaml.safe_dump(man))


def _state(s):
    """What the run's GlobalStreamView.state() saves (global_stream.py:301-327), taken from a host Stream."""
    carry = []
    for j, (kind, a, i, n) in enumerate(s.segs):
        lo = s.head if j == 0 else 0
        if kind == "doc":
            carry += a.tokens(i, lo, n).tolist()
        else:
            carry += [host.EOS] * (n - lo) if kind == "eos" else a[lo:n].tolist()
    return {
        "consumed_documents_per_source": {w.name: w.consumed for w in s.walkers},
        "epoch_per_source": {w.name: w.epoch for w in s.walkers},
        "mix_rng_state": s.rng.bit_generator.state,
        "carry_over": carry,
        "windows_emitted": s.tokens // host.SEQ_LEN,
    }


def _put(ckpt, step, name, payload):
    d = host.step_dir(step, ckpt)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(json.dumps(payload).encode() if isinstance(payload, dict) else payload)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """SEQ_LEN 8, micro-batches of 2 windows, 2 micro-batches a step until 64 tokens, 3 after; checkpoints every 2."""
    for k, v in {"SEQ_LEN": 8, "MICRO": 2, "BATCH_TOKENS": (32, 48, 64), "SWITCH_AT": (64, 10**9)}.items():
        monkeypatch.setattr(host, k, v)
    monkeypatch.setattr(host, "CKPT_EVERY", 2)
    monkeypatch.setattr(host, "_cur", None)
    data, ckpt = tmp_path / "shards", tmp_path / "ckpt"
    monkeypatch.setenv("OPEN1B_DATA", str(data))
    monkeypatch.setenv("OPEN1B_CKPT", str(ckpt))
    fresh = {"consumed_documents_per_source": {}, "epoch_per_source": {}, "carry_over": [], "windows_emitted": 0}
    fresh["mix_rng_state"] = np.random.default_rng(7).bit_generator.state
    _put(ckpt, 0, "global_stream.json", fresh)
    return types.SimpleNamespace(data=data, ckpt=ckpt)


def _expected_windows(n):
    """Source a alone: its documents in _perm order, epoch after epoch, each followed by EOS, cut into windows of
    SEQ_LEN + 1 with no overlap."""
    flat, counts = [x for docs in DOCS_A for x in docs], tuple(len(d) for d in DOCS_A)
    toks, epoch = [], 0
    while len(toks) < n * 9:
        toks += [t for g in host._perm(host.SEED, "a", epoch, counts) for t in flat[g] + [host.EOS]]
        epoch += 1
    return np.asarray(toks[: n * 9]).reshape(n, 9)


def test_perm_walks_each_shard_as_a_block():
    p = host._perm(42, "a", 0, (5, 2)).tolist()
    assert sorted(p) == list(range(7))
    assert sorted(p[:5]) == [0, 1, 2, 3, 4] or sorted(p[:2]) == [5, 6]  # shard 0's docs, then 1's, or the reverse


def test_one_source_stream_packs_documents_into_windows(toy, monkeypatch):
    monkeypatch.setattr(host, "SOURCES", (("a", 1.0),))
    _source(toy.data, "a", DOCS_A)
    s = host.Stream(0)
    got = [w for _ in range(4) for mb in s.take_step() for w in mb]  # 2 + 2 + 3 + 3 micro-batches, epochs roll over
    assert np.array_equal(np.stack(got), _expected_windows(20))
    assert s.tokens == host.consumed(4) == 160 and s.step == 4


def test_mix_weights_turn_token_shares_into_document_odds(toy, monkeypatch):
    monkeypatch.setattr(host, "SOURCES", (("a", 0.7), ("b", 0.3)))
    _source(toy.data, "a", DOCS_A)
    _source(toy.data, "b", DOCS_B)
    a, b = 0.7 / (23 / 7), 0.3 / (6 / 3)  # share / average document length
    assert np.allclose(host.Stream(0).p, [a / (a + b), b / (a + b)])


def test_batch_fn_resumes_from_checkpoints_and_maps_fresh_slots(toy, monkeypatch):
    monkeypatch.setattr(host, "SOURCES", (("a", 0.7), ("b", 0.3)))
    monkeypatch.setattr(host, "FRESH_STEP", 4)
    _source(toy.data, "a", DOCS_A)
    _source(toy.data, "b", DOCS_B)
    s, steps = host.Stream(0), []
    for step in range(6):
        if step % 2 == 0 and step:
            _put(toy.ckpt, step, "global_stream.json", _state(s))
        steps.append(s.take_step())

    def same(got, want):
        pairs = [(g["input_ids"].tolist(), g["labels"].tolist()) for g in got]
        return pairs == [(w[:, :-1].tolist(), w[:, 1:].tolist()) for w in want]

    assert all(same(host.batch_fn(k), steps[k]) for k in (3, 4, 5))  # restarts from step 2, then continues
    assert same(host.batch_fn(1), steps[1])  # behind the stream: restarts from step 0
    assert same(host.batch_fn(FRESH_SLOT + 1), steps[5])
    assert len(steps[1]) == 2 and len(steps[2]) == 3 and steps[1][0].shape == (2, 9)


def test_unfetched_shards_and_missing_state_fail_loudly(toy, monkeypatch):
    monkeypatch.setattr(host, "SOURCES", (("a", 1.0),))
    _source(toy.data, "a", DOCS_A)
    for f in (toy.data / "a").glob("*.bin"):
        size = f.stat().st_size
        f.unlink()
        with open(f, "wb") as g:
            g.truncate(max(size, 1 << 20))  # fetch_interval's sparse stand-in
    with pytest.raises(FileNotFoundError, match="not fetched"):
        host.Stream(0).take_step()
    host.Stream(0).take_step(lambda m: False)  # walking without reading needs only the .idx
    monkeypatch.delenv("OPEN1B_DATA")
    with pytest.raises(RuntimeError, match="not exact"):
        host.batch_fn(0)


def _chain(chain, windows):
    """state_hash.py:183-195, written out again: blake2b-256 over the chain, then per sorted key the name, dtype and
    shape strings, each NUL-terminated, and the raw bytes."""
    t = torch.as_tensor(np.asarray(windows), dtype=torch.int64)
    h = hashlib.blake2b(chain, digest_size=32)
    for k, v in sorted({"input_ids": t[:, :-1], "labels": t[:, 1:]}.items()):
        h.update(f"{k}\0torch.int64\0{tuple(v.shape)}\0".encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.digest()


def test_verify_batch_hash_rebuilds_a_ranks_chain(toy, monkeypatch):
    monkeypatch.setattr(host, "SOURCES", (("a", 1.0),))
    monkeypatch.setattr(host, "DP_WORLD", 2)
    _source(toy.data, "a", DOCS_A)
    w = _expected_windows(20)  # steps 0-3: 2 + 2 + 3 + 3 micro-batches of 2 windows
    mbs = [w[i : i + 2] for i in range(0, 20, 2)]
    # micro m of each step goes to rank m % 2 (batch_schedule.py:141-150); a global m % 2 would differ at step 3
    owned = {0: [0, 2, 4, 6, 7, 9], 1: [1, 3, 5, 8]}
    for rank, own in owned.items():
        start = bytes(range(32)) if rank else bytes(32)
        chain = start
        for i in own:
            chain = _chain(chain, mbs[i])
        _put(toy.ckpt, 0, f"batch_hasher.rank_{rank}.bin", start)
        _put(toy.ckpt, 4, f"batch_hasher.rank_{rank}.bin", chain)
    assert host.verify_batch_hash(0, 0, 4) and host.verify_batch_hash(1, 0, 4)
    _put(toy.ckpt, 4, "batch_hasher.rank_0.bin", _chain(bytes(32), mbs[0]))
    assert not host.verify_batch_hash(0, 0, 4)


# ---- open1b_run wiring ----


def test_run_spike_passes_the_hosts_hooks(monkeypatch):
    from research.gpu import open1b_run

    seen = {}
    monkeypatch.setattr(host, "model", lambda device: _tiny())
    monkeypatch.setattr(ns, "load_open1b", lambda path, names: seen.update(path=path, names=names) or "snap")
    monkeypatch.setattr(ns, "audit", lambda *a, **kw: seen.update(args=a, **kw) or {})
    out = open1b_run.run_spike(host, 1781, "/c/step_{step:09d}/dcp")
    assert out["checkpoints"] == [1700, 1800] and seen["path"] == "/c/step_000001700/dcp"
    assert seen["names"] == host.names(_tiny()) and seen["init"] == "snap"
    assert seen["lr_at"] is host.lr_at and seen["make_opt"] is host.make_opt and seen["post_step"] is host.post_step
    assert seen["args"][1] is host.batch_fn and seen["loss_fn"] is host.loss_fn
