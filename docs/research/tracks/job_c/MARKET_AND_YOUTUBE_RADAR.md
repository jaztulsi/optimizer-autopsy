# Market radar, 19 December 2026

What is moving in optimizers and nearby fields, and why each item matters for optimizer state after a loss spike.

**How much was read.** [A] = abstract read. [S] = search result, title or snippet only. Nothing here was read in full unless it says so. No number below comes from our own runs.

## 1. Optimizers

| Work | Read | Why it matters here |
|---|---|---|
| Muon at scale, [2502.16982](https://arxiv.org/abs/2502.16982) | S | Muon is now a pretraining default. It keeps a momentum and no v, so the Adam v story does not carry over |
| Fantastic Pretraining Optimizers, [2509.02046](https://arxiv.org/abs/2509.02046) | S | Muon's and SOAP's lead shrinks with model size (about 1.4× at 0.1B to 1.1× at 1.2B), so stability may decide between them |
| Musec, [2609.11655](https://arxiv.org/abs/2609.11655) | A | Says Muon has loss spikes and clips momentum singular values. **Closest rival for a fix** |
| TrasMuon, [2602.13498](https://arxiv.org/abs/2602.13498) | A | Says Muon is weak against high-energy bursts; rescales and adds an energy trust region |
| SPECTRA, "Enhancing LLM Training via Spectral Clipping", [2603.14315](https://arxiv.org/abs/2603.14315) | A | Gradient noise can be a few huge singular values; clips them before the optimizer. **Closest rival for the spike picture** |
| When Momentum Becomes Stale, [2612.10927](https://arxiv.org/abs/2612.10927) | A | Finite Newton–Schulz steps saturate on strong stale directions after a data switch |
| Spectral Scaling Laws of Muon, [2606.04058](https://arxiv.org/abs/2606.04058) | A | Momentum singular-value quantiles follow power laws in model size; small ones are not orthonormalized |
| 2610.30280, 2609.33047, 2609.33194, 2602.21545 | A | Known errors of the Newton–Schulz step, not tied to spikes |
| Muon and the edge of stability, [2609.34915](https://arxiv.org/abs/2609.34915), code `cyzebra/Muon-Sublates-the-Edge-of-Stability-in-LLM-Pretraining` | S | Stability theory for Muon |
| SOAP, [2409.11321](https://arxiv.org/abs/2409.11321); KL-SOAP, [2509.03378](https://arxiv.org/abs/2509.03378); SOAP basis updates, [2605.26327](https://arxiv.org/abs/2605.26327) | S | Adam in a rotating basis: the state now includes the basis itself |
| FOAM is two papers: "Blocked State Folding", [2512.07112](https://arxiv.org/abs/2512.07112), and adaptive damping for Shampoo, [2606.02365](https://arxiv.org/abs/2606.02365) | S | Cite by number, or readers will look up the wrong one |
| SkewAdam, "Where Should Optimizer State Live?", [2607.19058](https://arxiv.org/abs/2607.19058) | S | State split across memory tiers for MoE: less state to inspect and repair |
| LoRA-Pre, "Taming Momentum", [2602.24283](https://arxiv.org/abs/2602.24283) | S | Low-rank momentum. A spike that is itself low-rank could fill the whole budget |
| Scion variant, [2611.15291](https://arxiv.org/abs/2611.15291); LionMuon, [2609.35297](https://arxiv.org/abs/2609.35297) | S | Same family as Muon: momentum with a norm constraint |
| SPAM, [2501.06842](https://arxiv.org/abs/2501.06842), code `TianjinYellow/SPAM-Optimizer` (no license: do not copy) | S | Baseline already reimplemented in this repo |
| AdaGC, [2502.11034](https://arxiv.org/abs/2502.11034), code in `PaddlePaddle/PaddleFleet` | S | Same |
| ZClip, code `bluorion-com/ZClip` (Apache-2.0) | code in repo | Same |

## 2. Spikes, routers and low precision

| Work | Read | Why it matters here |
|---|---|---|
| The Role of Quantization in Loss Spikes, [2610.38277](https://arxiv.org/abs/2610.38277) | S | Ties low precision to spikes directly |
| FP4/FP8 training: 2606.20381, 2605.09825, 2602.02047, 2611.12832, 2604.08826 | S | Lower precision adds another source of one-off bad gradients |
| MoE routing and collapse: 2605.08292, 2603.11535, 2604.07030 | S | An expert matrix carries a small share of the global gradient norm, so a global clip can miss a spike in it |
| MSign, [2602.01734](https://arxiv.org/abs/2602.01734) | S | Stable rank of the *weights* drops before failure |
| Loss-spike work: 2506.04805, 2609.18314, 2507.06464 | S | Prevention and detection, not repair of state |

## 3. Nearby fields

| Field | Works | Read | What could carry over |
|---|---|---|---|
| RL collapse (GRPO, PPO, RLVR) | 2606.16154, 2602.01103, 2602.15620, 2605.21125, 2512.04220, 2601.04411, 2605.19425 | S | 2602.15620 blames a tiny share of tokens, about 0.01%. Suggests accounting for moments by token |
| Model editing | AlphaEdit [2410.02355](https://arxiv.org/abs/2410.02355); AlphaEdit+ (ACL Findings 2026); FedAlphaEdit 2610.11033; 2606.26783; 2510.01172 | S | Edit only in the null space of what must be kept |
| Speculative decoding and KV caches | 2604.26412, 2510.22876, 2609.33184 | S | Draft, check, roll back only the bad tail |
| Unlearning | "Form and Function", 2605.17590; "Shape of Memory", 2604.23046; 2611.38614 | S | Treats optimizer state as part of what must be unlearned |
| Continual learning | "Hidden Failure Modes of Gradient Modification under Adam", 2604.22407; 2404.02754 | S | Projected gradients are rescaled by Adam's v |

## 4. Talks

Details and links: `../youtube_arxiv_notes/TALKS.md`. Three searches found slides and event pages but **no YouTube recording that could be confirmed**, so no video is cited.

## 5. What the scan says

1. Attention has moved from Adam to Muon-type optimizers, and spikes are reported there too.
2. The published Muon fixes shrink large singular values. In the searches done, none measures what one spike does to the *other* directions, or for how long.
3. Every fix is judged by final loss across whole runs. None uses matched replays of one spike, which is this project's instrument.
