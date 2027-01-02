"""OPEN-1B host for research.gpu.open1b_run: the model, the run's own batches, its loss, optimizer, LR and LSQ refresh.

Rebuilt from github.com/gensyn-ai/open-transformers, public tag open-1b (commit d7b7b674, Apache-2.0). The sha the
task pinned (ad3276b4) is not public (GitHub API: 422), so nothing here is checked against it [UNV]. File:line
citations are into that tag's src/pretrain/.

Transcribed from their code:
  - parameter names and registration order; the checkpoint's 340 keys are a CPU test;
  - the two AdamW groups and their order (optim/adamw.py:21-63);
  - the batch-size phases and the token clock (train/batch_schedule.py:31-100, train/loop.py:1062-1067);
  - the cosine LR on tokens (optim/schedules.py:25-48) and the z-loss (fused_loss.py:44-70);
  - the LSQ scale refresh after every step (loop.py:1069-1084, config/schema.py:87-94);
  - the data stream: source mix, document walk, packing, EOS and collation (data/loader.py, mix_sampler.py,
    global_stream.py), resumed from each checkpoint's global_stream.json.
Not theirs [UNV]: their closed `repop` package holds the kernels: RMSNorm, RoPE cos/sin, Linear, the LSQ
fake-quant forward, the int8-PV flash attention and the fused AdamW. Here they are plain torch:
  - SDPA attention with no int8 PV (no int8-PV kernel is assumed on ROCm);
  - an LSQ forward written from the LSQ paper (Esser et al. 2020);
  - torch.optim.AdamW.
So training is not bitwise theirs. open1b_run's replay_rel_err, scored against the real m and v, measures the gap.

On the box, set two environment variables:
  - OPEN1B_DATA: the folder holding <source>/manifest.yaml and the fetched shards (fetch_interval's <dest>/shards);
  - OPEN1B_CKPT: the folder holding step_XXXXXXXXX/.
batch_fn needs the checkpoints at s0-100 and s0 for each spike (1600 and 1700; 43600 and 43700), at FRESH_STEP, and
the shards those intervals touch. Before the audit, run verify_batch_hash(0, 1700, 1800): it rebuilds rank 0's
micro-batches and compares them with the run's own batch_hasher chain.
"""

import hashlib
import json
import math
import os
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from research.autopsy.paired_shrink import FRESH_SLOT

# configs/train/1b_repop_v2.yaml as resolved in the checkpoint's meta.json ("config_resolved").
CFG = {
    "n_layers": 24,
    "d_model": 2048,
    "n_heads": 16,
    "n_kv_heads": 4,
    "head_dim": 128,
    "ffn": 5632,
    "vocab": 128256,
    "max_seq": 4096,
    "rope_theta": 5e5,
    "swa_window": 512,
    "swa_full_every": 5,
}
EPS, SEQ_LEN, MICRO, SEED, EOS, DP_WORLD = 1e-5, 4096, 4, 42, 0, 48
SOURCES = (
    ("dclm_baseline", 0.6671),
    ("fineweb_edu", 0.1327),
    ("stack_v2_permissive", 0.1203),
    ("proof_pile_2", 0.0799),
)
BATCH_TOKENS, SWITCH_AT = (3_145_728, 4_718_592, 9_437_184), (4_000_000_000, 360_000_000_000)
TOTAL_TOKENS, PEAK_LR, WARMUP_STEPS, MIN_LR_FRAC, Z_LOSS, QMAX = 400_000_000_000, 4.5e-4, 667, 0.1, 1e-4, 127
ACT_QUANT = True  # QAT act_bits 8; how repop scales activations is not public [UNV]
NO_DECAY = (".bias", "norm.weight", ".rope_", "q_norm.weight", "k_norm.weight", "tok_embeddings")
TOKENS_PER_STEP = BATCH_TOKENS[1]  # the main phase: 288 micro-batches of 4 x 4096 (batch_schedule.py:84-100)
# Steps count from 0, as their loop does: step s is the update made with optimizer_step == s before its increment.
# The skip rule fires on that count (loop.py:992-993) and the checkpoint step_{N:09d} is saved after N updates
# (loop.py:646-650, 1067; checkpoint.py:285). The two skip-rule trips, from the run's spike_protocol.json
# (spike_protocol.py:85-92):
SPIKES = (1781, 43736)
CKPT_EVERY, FRESH_STEP = 100, 50_000  # FRESH_STEP: date_state's fresh slots, past every audited fork (44041)
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float32, 7: np.float64}
DTYPES.update({8: np.uint16, 9: np.uint32})


# ---- model (model/modules/*_repop.py; their names, their registration order) ----


class RMSNorm(nn.Module):
    def __init__(self, dim, affine=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x):
        xf = x.float()
        out = (xf * xf.pow(2).mean(-1, keepdim=True).add(EPS).rsqrt()).to(x.dtype)
        return out if self.weight is None else out * self.weight


def _ste(t):
    return (t.round() - t).detach() + t


class LSQLinear(nn.Module):
    """Linear layer with an 8-bit LSQ fake-quantized weight, one scale per output row [UNV: repop's forward]."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * 0.02)
        self.weight_scale = nn.Parameter(torch.empty(n_out))
        refresh(self)

    def forward(self, x):
        g = (self.weight.shape[1] * QMAX) ** -0.5
        s = (self.weight_scale * (1 - g)).detach() + self.weight_scale * g  # LSQ's gradient scale
        w = _ste((self.weight / s[:, None]).clamp(-QMAX, QMAX)) * s[:, None]
        if ACT_QUANT:  # per token, so no later token moves an earlier one's scale [UNV: repop's granularity]
            sx = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / QMAX
            x = _ste((x / sx).clamp(-QMAX, QMAX)) * sx
        return F.linear(x, w)


@torch.no_grad()
def refresh(layer):
    """scale = 2 mean|w_row| / sqrt(QMAX) (config/schema.py:87-94); the run redoes it after every step."""
    layer.weight_scale.copy_(2 * layer.weight.abs().mean(1) / math.sqrt(QMAX))


def rope_tables(c):
    hd = c["head_dim"]
    inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(c["max_seq"], dtype=torch.float32), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    while cos.dim() < x1.dim():
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        d, self.h, self.kv, self.hd = c["d_model"], c["n_heads"], c["n_kv_heads"], c["head_dim"]
        self.wq = LSQLinear(d, self.h * self.hd)
        self.wk = LSQLinear(d, self.kv * self.hd)
        self.wv = LSQLinear(d, self.kv * self.hd)
        self.wo = LSQLinear(self.h * self.hd, d)
        self.q_norm, self.k_norm = RMSNorm(self.hd, affine=False), RMSNorm(self.hd, affine=False)
        # attention_repop.py: every 5th layer and the last one see the whole context, the rest a 512-token window.
        full = layer % c["swa_full_every"] == c["swa_full_every"] - 1 or layer == c["n_layers"] - 1
        self.window = 0 if full else c["swa_window"]

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = apply_rope(self.q_norm(self.wq(x).view(B, T, self.h, self.hd)), cos, sin).transpose(1, 2)
        k = apply_rope(self.k_norm(self.wk(x).view(B, T, self.kv, self.hd)), cos, sin).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        if self.window:  # key j is visible from query i when 0 <= i - j < window [UNV: their edge]
            i = torch.arange(T, device=x.device)
            d = i[:, None] - i[None, :]
            mask = (d >= 0) & (d < self.window)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.wo(o.transpose(1, 2).reshape(B, T, -1))


class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_gate_up = LSQLinear(c["d_model"], 2 * c["ffn"])
        self.w_down = LSQLinear(c["ffn"], c["d_model"])

    def forward(self, x):
        gate, up = self.w_gate_up(x).chunk(2, -1)
        return self.w_down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.norm1 = RMSNorm(c["d_model"])
        self.attn = Attention(c, layer)
        self.norm2 = RMSNorm(c["d_model"])
        self.ffn = FFN(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.ffn(self.norm2(x))


class Llama3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embedding = nn.ModuleDict(
            {
                "tok_embeddings": nn.Embedding(c["vocab"], c["d_model"]),
                "output": nn.Linear(c["d_model"], c["vocab"], bias=False),
            }
        )
        self.emb_norm = RMSNorm(c["d_model"])
        cos, sin = rope_tables(c)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList(Block(c, i) for i in range(c["n_layers"]))
        self.norm_out = RMSNorm(c["d_model"])

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb_norm(self.embedding["tok_embeddings"](idx))
        for b in self.blocks:
            x = b(x, self.rope_cos[:T], self.rope_sin[:T])
        return self.embedding["output"](self.norm_out(x))


def model(device):
    with torch.device(device):
        return Llama3(CFG)


def loss_fn(model, mb):
    """Cross-entropy plus Z_LOSS * mean(logsumexp^2), in fp32 (fused_loss.py:44-70). No ignored label."""
    dev = next(model.parameters()).device
    x, y = mb["input_ids"].to(dev), mb["labels"].to(dev)
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        logits = model(x)
    # ponytail: materializes fp32 logits (about 8 GB per 4 x 4096 micro-batch); chunk over rows if it OOMs.
    z = logits.float().flatten(0, 1)
    lse = z.logsumexp(-1)
    return (lse - z.gather(1, y.reshape(-1, 1)).squeeze(1)).mean() + Z_LOSS * lse.pow(2).mean()


# ---- optimizer, LR, refresh ----


def _groups(model):
    """(decay, no_decay) as [(name, param)], each in named_parameters order (optim/adamw.py:21-63)."""
    decay, rest = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (rest if p.dim() < 2 or any(s in n for s in NO_DECAY) else decay).append((n, p))
    return decay, rest


def names(model):
    """Parameter names in the optimizer's order: the checkpoint's optim.state.N is the N-th of these."""
    return [n for g in _groups(model) for n, _ in g]


def make_opt(model, hp):
    decay, rest = _groups(model)
    groups = [
        {"params": [p for _, p in decay], "weight_decay": hp["wd"]},
        {"params": [p for _, p in rest], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=hp["lr"], betas=hp["betas"], eps=hp["eps"])


def post_step(model):
    """After every step, skipped or not (loop.py:1069-1084)."""
    for m in model.modules():
        if isinstance(m, LSQLinear):
            refresh(m)


def _micros_at(tokens):
    """Micro-batches in a step that starts at `tokens` consumed (batch_schedule.py:31-100)."""
    size = next(b for b, s in zip(BATCH_TOKENS, (*SWITCH_AT, math.inf)) if tokens < s)
    return -(-size // (MICRO * SEQ_LEN))


def consumed(step):
    """Tokens consumed before step `step` (loop.py:1062-1066)."""
    t = 0
    for _ in range(step):
        t += _micros_at(t) * MICRO * SEQ_LEN
    return t


def micros(step):
    return _micros_at(consumed(step))


def lr_at(step):
    """Linear warmup over 667 warmup-phase steps of tokens, then cosine to 10% at 400B tokens, on the tokens consumed
    before the step (optim/schedules.py:25-48, loop.py:821)."""
    c, warm = consumed(step), WARMUP_STEPS * BATCH_TOKENS[0]
    low = PEAK_LR * MIN_LR_FRAC
    if c < warm:
        return PEAK_LR * c / max(warm, 1)
    frac = min(max((c - warm) / max(TOTAL_TOKENS - warm, 1), 0.0), 1.0)
    return low + 0.5 * (PEAK_LR - low) * (1 + math.cos(math.pi * frac))


# ---- the run's own batches ----


def _env(key):
    v = os.environ.get(key)
    if not v:
        raise RuntimeError(f"batch_fn is not exact without the run's own data and stream state: set {key}")
    return v


def step_dir(step, root=None):
    """A checkpoint folder; its DCP shards are in step_dir(step) / "dcp" (checkpoint.py:285, 624)."""
    return Path(root or _env("OPEN1B_CKPT")) / f"step_{step:09d}"


class _Shard:
    """One .idx/.bin pair (indexed_dataset.py). The .idx is read now, the .bin only when a window needs its tokens."""

    def __init__(self, prefix):
        self.idx, self.bin = Path(prefix).with_suffix(".idx"), Path(prefix).with_suffix(".bin")
        with open(self.idx, "rb") as f:
            magic, ver, code, self.n, _ = struct.unpack("<8sQBqq", f.read(33))
        if magic != b"MMIDIDX\0" or ver != 1:
            raise ValueError(f"{self.idx}: not a version-1 indexed shard")
        self.dtype, self.off, self._tok = DTYPES[code], np.memmap(self.idx, np.int64, "r", 33, (self.n + 1,)), None

    def length(self, i):
        return int(self.off[i + 1] - self.off[i])

    def tokens(self, i, a, b):
        if self._tok is None:
            # fetch_interval leaves sparse all-zero .bin stand-ins for shards its interval never reads
            # (fetch_interval.py:337-371). ponytail: "sparse" = under half the size on disk; a compressing file system
            # can trip it on a real shard, and that fails loudly, never silently.
            st = self.bin.stat() if self.bin.exists() else None
            if st is None or st.st_blocks * 512 < st.st_size // 2:
                raise FileNotFoundError(f"{self.bin} is not fetched (missing or a sparse stand-in); this step needs it")
            self._tok = np.memmap(self.bin, self.dtype, "r")
        s = int(self.off[i])
        return np.asarray(self._tok[s + a : s + b], dtype=np.int64)


def _name_hash(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")


@lru_cache(8)
def _perm(seed, name, epoch, counts):
    """One source's document order for an epoch (mix_sampler.py:143-183)."""
    h, cum = _name_hash(name), np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])
    order = np.random.default_rng(np.array([seed, h, epoch], dtype=np.uint64)).permutation(len(counts))
    rngs = (np.random.default_rng(np.array([seed, h, epoch, int(s)], dtype=np.uint64)) for s in order)
    return np.concatenate([r.permutation(counts[s]) + int(cum[s]) for r, s in zip(rngs, order)])


class _Walker:
    """One source's document walk, rank 0 of world 1 as the global stream runs it (mix_sampler.py:199-220)."""

    def __init__(self, name, shards, consumed=0, epoch=0):
        self.name, self.shards, self.consumed, self.epoch = name, shards, consumed, epoch
        self.counts = tuple(s.n for s in shards)
        self.cum = np.concatenate([[0], np.cumsum(np.asarray(self.counts, dtype=np.int64))])

    def next(self):
        perm = _perm(SEED, self.name, self.epoch, self.counts)
        if self.consumed >= perm.size:
            self.epoch, self.consumed = self.epoch + 1, 0
            perm = _perm(SEED, self.name, self.epoch, self.counts)
        g = int(perm[self.consumed])
        self.consumed += 1
        s = int(np.searchsorted(self.cum, g, side="right") - 1)
        return self.shards[s], g - int(self.cum[s])


class Stream:
    """The global window stream resumed from checkpoint `step`'s global_stream.json (global_stream.py:149-357).
    It walks every window, reading tokens only for the micro-batches asked for."""

    def __init__(self, step, data=None, ckpt=None):
        data = Path(data or _env("OPEN1B_DATA"))
        st = json.loads((step_dir(step, ckpt) / "global_stream.json").read_text())
        self.step, self.tokens = step, consumed(step)
        if st["windows_emitted"] * SEQ_LEN != self.tokens:
            raise ValueError(f"step {step}: {st['windows_emitted']} windows emitted, not {self.tokens} tokens")
        self.walkers, avg, w = [], [], []
        for name, weight in SOURCES:
            man = yaml.safe_load((data / name / "manifest.yaml").read_text())
            shards = [_Shard(data / name / s["prefix"]) for s in man["shards"]]
            n = man["name"]
            done, epoch = st["consumed_documents_per_source"].get(n, 0), st["epoch_per_source"].get(n, 0)
            self.walkers.append(_Walker(n, shards, done, epoch))
            tok, docs = sum(s["token_count"] for s in man["shards"]), sum(s["num_documents"] for s in man["shards"])
            avg.append(tok / max(docs, 1))
            w.append(weight)
        doc_w = [x / a for x, a in zip(w, avg)]  # loader.py:59-88, token shares to document odds
        total = sum(doc_w)
        w = [x / total for x in doc_w]
        total = sum(w)  # global_stream.py: the view normalises once more
        self.p = np.asarray([x / total for x in w], dtype=np.float64)
        self.rng = np.random.default_rng(np.array([SEED], dtype=np.uint64))
        self.rng.bit_generator.state = st["mix_rng_state"]
        co = np.asarray(st["carry_over"], dtype=np.int64)
        self.segs, self.head, self.buf = ([("lit", co, None, co.size)] if co.size else []), 0, int(co.size)

    def _refill(self):
        shard, i = self.walkers[int(self.rng.choice(len(self.walkers), p=self.p))].next()
        n = shard.length(i)
        self.segs += [("doc", shard, i, n), ("eos", None, None, 1)]
        self.buf += n + 1

    def _take(self, n, read):
        out, left = [], n
        while left:
            kind, a, i, length = self.segs[0]
            k = min(length - self.head, left)
            if read:
                if kind == "doc":
                    out.append(a.tokens(i, self.head, self.head + k))
                else:
                    out.append(np.full(k, EOS, np.int64) if kind == "eos" else a[self.head : self.head + k])
            self.head += k
            left -= k
            if self.head == length:
                self.segs.pop(0)
                self.head = 0
        self.buf -= n
        return np.concatenate(out) if read else None

    def _window(self, read):
        while self.buf < SEQ_LEN + 1:
            self._refill()
        return self._take(SEQ_LEN + 1, read)

    def take_step(self, keep=lambda m: True):
        """One step's micro-batches in order: a [MICRO, SEQ_LEN + 1] array where keep(m), else None."""
        out = []
        for m in range(_micros_at(self.tokens)):
            wins = [self._window(keep(m)) for _ in range(MICRO)]
            out.append(np.stack(wins) if keep(m) else None)
        self.tokens += len(out) * MICRO * SEQ_LEN
        self.step += 1
        return out


def _collate(a):
    t = torch.from_numpy(a).long()  # loader.py:37-45
    return {"input_ids": t[:, :-1].contiguous(), "labels": t[:, 1:].contiguous()}


_cur = None  # the stream batch_fn last read; consecutive steps continue it


def batch_fn(step):
    """The run's own micro-batches for step `step`, as CPU tensors (loss_fn moves them). Slots from FRESH_SLOT on
    (natural_spike.date_state's unseen batches) map to steps from FRESH_STEP on."""
    global _cur
    if step >= FRESH_SLOT:
        step = FRESH_STEP + step - FRESH_SLOT
    base = step // CKPT_EVERY * CKPT_EVERY
    if _cur is None or not base <= _cur.step <= step:
        _cur = Stream(base)
    while _cur.step < step:
        _cur.take_step(lambda m: False)
    return [_collate(a) for a in _cur.take_step()]


def hash_update(chain, batch):
    """RunningBatchHasher.update (train/state_hash.py:183-195): the next 32-byte chain after one micro-batch."""
    h = hashlib.blake2b(digest_size=32)
    h.update(chain)
    for k in sorted(batch):
        t = batch[k]
        for part in (k, str(t.dtype), str(tuple(t.shape))):
            h.update(part.encode("utf-8"))
            h.update(b"\0")
        h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.digest()


def verify_batch_hash(rank, a, b, data=None, ckpt=None):
    """True if rank `rank`'s rebuilt micro-batches for steps a..b-1 carry its batch_hasher chain from checkpoint a's
    value to checkpoint b's. The run feeds each owned micro-batch (index m % DP_WORLD == rank,
    batch_schedule.py:143-150) before the device copy, skipped steps too (loop.py:855-860). [UNV] the file is named by
    global rank and the stream strides by DP rank; with no tensor parallelism they agree, and rank 0 is 0 in both."""
    chain, s = (step_dir(a, ckpt) / f"batch_hasher.rank_{rank}.bin").read_bytes(), Stream(a, data, ckpt)
    for _ in range(a, b):
        for x in s.take_step(lambda m: m % DP_WORLD == rank):
            if x is not None:
                chain = hash_update(chain, _collate(x))
    return chain == (step_dir(b, ckpt) / f"batch_hasher.rank_{rank}.bin").read_bytes()
