# OPTIMIZER AUTOPSY — research code

Fork training at the moment a loss spike hits, measure who wrote the lasting damage (the spike step or Adam's
memory of it), and undo it.
Plan: [PLAN_V8.md](../PLAN_V8.md) · state: [docs/SUMMARY.md](../docs/SUMMARY.md) · site: <https://jaztulsi.github.io/optimizer-autopsy/> · reuse map: [EXTERNAL_TOOLS.md](EXTERNAL_TOOLS.md)

All code lives under `research/`. The repo-root `index.html` is the GitHub Pages site, so it stays at the root.

## Layout and status (2026-11-23)

| Package | Role | Status |
|---|---|---|
| `harness/` | **C1**, the instrument: determinism, preflight, secrets, name-keyed `(w,m,v)` snapshots, trunk and fork runs, the Δ = 0 gate, the LR schedule (`schedule.py`: warmup + cosine / WSD, set inside the training loop) | ✅ Δ = 0 on T4, P100 and the AMD MI300X; `schedule.py` has CPU tests (CI-tested), not GPU-run (prereg-v2 is constant-LR) |
| `autopsy/` | P1 code: RML undo (m / v / m+v, top-k v, cooldown), planted probes, 1-ulp placebo floor (weight / gradient / optimizer-state arms, zero-perturbation check, data-order forks, `--battery chaos`), dose meter, the GPU driver `mve`, the sealed report + chaos-fork release table, bit-flip fault recipes + the parity residual (`faults.py`) | ◐ CI-tested; core, placebo, dose, cooldown, chaos (K ≤ 16) and repair arms GPU-run on the MI300X (2026-11-10); `faults.py` has CPU tests (CI-tested), not GPU-run |
| `spikes/` | Spike recipes (`lr_bump` multiplies the schedule; `sdc_grad` / `v_bitflip` / `m_bitflip` come from `autopsy/faults.py`), detector, capture driver (v̄ + snapshots), natural-spike search, K2 manifest | ◐ 3 recipes ran on the MI300X; capture self-check passed on the MI300X (2026-11-10); capture saves a debiased v̄ at each normal step and `k2.py` records them (`normal_vbar_uris`), since 2026-11-22 (not GPU-run) |
| `baselines/` | skip, clip, resets, v̄, SPAM, ZClip, AdaGC, skip-step, as fork interventions | ◐ CI-tested; ran on the MI300X in the repair battery at default settings (2026-11-10); `Brollback` merged (PR #20), wired into `mve` (PR #21); bitwise replay check owed; `Bspam_clip` / `Bspam_reset` (PR #28, merged 2026-11-22) |
| `analysis/` | held-out eval (token-disjoint slots), stats, attribution, figures | ◐ eval done; stats partial (exact sign-flip test `sign_flip_p` added 2026-11-22, CPU test); `damage_law.py`: the echo law X4 checks (CPU test); `prereg_v3.py`: the prereg-v3 scorer (Families A and B, S1–S3, v2's H-A..H-F and chaos labels; readings R1–R18 in its docstring, R9–R18 accepted by Jasraj on 2026-12-20 UTC before the results were opened; CPU tests, some on v2's seed-0 JSON; it scored prereg-v3, see `docs/prereg_v3_results.md`); figures stub (PR #23 open, dummy data) |
| `localizer/` | **C2**: which state coordinates carry the damage (SNR, curvature, poison score) | ◐ `curvature.py` (HVP on the GPT loss, the preconditioned H̃, top-k eigsh) and `poison.py`'s `VBarAccumulator`, by Avyank (PR #15, merged 2026-11-22; CPU tests in `tests/test_localizer.py`, not run on a GPU; `gpu/curvature_run.py` is the GPU check). PR #40 (merged 2026-11-22) adds `snr.py`, the poison score and selection, `pipeline.py`, `stability.py`, `validate.py` and `gpu/localize_run.py` (output: PLAN_V8 §6.4); CPU tests, not run on a GPU |
| `repair/` | **C3**: edit the localized optimizer state | ◐ `operator.py`: the selective repair operator on PLAN_V8 §6.4 Localizations (modes reset / restore / clamp / undo, global when `loc=None`; `apply`, `repair`, `as_intervention`, `as_pre_step`; ran at c = 1 on the MI300X box of 19 to 20 Dec 2026; kept as an appendix negative result, `docs/theory_results.md`; behind `mve --battery repair --c3` as the exploratory `C3-undo@lag` and `Bclamp@lag` arms). RML-1 in `autopsy/` covers part of it. RML-2's core is in `autopsy/probation.py` (PR #27), wired into `mve` as the `RML2` and `RML2@win` arms (PR #30, merged 2026-11-20; CPU tests, not run on a GPU), with its echo checks X4 as `mve --battery echo` (`autopsy/echo.py`; PR #51, CPU tests, not run on a GPU); RML-3 is designed (PLAN_V8 §6.5); part 1 of its kill test is ready: the read-only measurement hook `autopsy/appeal.py` and the `hard_rows` recipe (`spikes/induce.py`), run as `mve --battery appeal` (PR #50; CPU tests, not run on a GPU). Appeal itself is unbuilt until that test passes. CWB (RML-1 + w, A5) is `autopsy/cwb.py`, behind `mve --cwb` (CPU tests, not run on a GPU). `triage.py`: damage triage (PLAN_V8 R-F6, exploratory), a read-only feature hook on `mve`'s dose arms and a numpy logistic fit (PR #32, merged 2026-11-20; CPU tests, not run on a GPU) |
| `theory/` | closed-form predictions (ψ_k, AR(2), echo / stall laws) | ◐ `coupling.py`: R-F2's m+v coupling law, CPU-tested (`tests/test_coupling.py`), frozen prediction in `README.md`; the rest not written |
| `data/` | tokenize + shard the corpus (uint16 memmap; a batch is a pure function of the step) | ✅ |
| `model/` | nanoGPT: proxy (≈ 11M params, ≈ 1.3M outside the tied token embedding) and 124M | ✅ proxy trains on the MI300X |
| `experiments/` | `proxy/` and `llm124m/` configs; their drivers (`smoke.py`, `run.py`) are TODO stubs; use `autopsy.mve` | ◐ |
| `gpu/` | `step_timer`, the cross-process gate `xproc_gate.py`, older evidence scripts; all run on the MI300X (this folder was `kaggle/` until 2026-11-01). `exea_prereg_v3.sh`: prereg-v3's runner for Exea Reserve, which the root `exea.md` calls; it can resume. `exea_rml.sh`: kill test part 1 and X4, not in `exea.md` until the go-ahead. `open1b_run.py`: the OPEN-1B natural-spike audit (two skip-rule spikes, Isochron dates, four 300-step arms against B*; external validity), CPU-tested, not run | ✅ ran on the MI300X; `exea_prereg_v3.sh` and `exea_rml.sh` not run |
| `tests/` | CPU tests, run in GitHub CI only | ✅ |

## Compute

- **GPU:** the AMD MI300X only, and only with the user's go-ahead. **Kaggle is paused, Colab is unused, and
  nothing runs on personal machines** (not even tests).
- **Tests and lint:** GitHub CI.
- **Artifacts** (checkpoints, snapshots, shards, spike sets): the Hugging Face Hub.
- **Logs:** wandb.

## Secrets

Never committed. `harness.secrets` resolves them from env, Kaggle Secrets, Colab userdata or `.env`:
- `HF_TOKEN`: Hugging Face Hub read/write.
- `WANDB_API_KEY`: wandb logging.

## Determinism (read this first)

`CUBLAS_WORKSPACE_CONFIG=:4096:8` **must be set before torch is imported**: on the MI300X, pass it with
`docker exec -e` (see `results/mi300x_2026-10-27/t1_pilot/run.sh`). `harness.determinism` handles the rest (seeds,
deterministic algorithms). Forks require bit-identical replay. Don't edit `harness/determinism.py` or
`harness/preflight.py` without flagging it first (`CLAUDE.md` §1).

## Run (MI300X)

```
python -m research.gpu.step_timer
python -m research.autopsy.mve --config results/mi300x_2026-10-27/t1_pilot/config.yaml \
    --kind corrupt_batch --inject-step 160 --seed 0 --out results/autopsy           # one P1 instance
python -m research.autopsy.mve ... --placebo 8 --plant-coefs 1,3,10,30          # prereg-v2 arms (after the tag)
python -m research.autopsy.mve ... --battery repair --lag 3                     # C-4 repair battery
python -m research.autopsy.mve --config ... --battery chaos --inject-step 1000 \
    --placebo 111 --placebo-channels w,g,opt --data-forks 8                      # chaos floor (docs/chaos_floor.md)
```

Install: `pip install -r research/requirements.txt`. Dev tools go in the root `requirements-dev.txt`, never here.
