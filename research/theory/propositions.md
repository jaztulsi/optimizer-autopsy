# Five propositions

**Status.** Draft, not yet reviewed (the Research Agent checks the proofs and prior art). The frozen R-F2 prediction in
[`README.md`](README.md) and `coupling.py` is unchanged. Two statements differ from how they were first worded; each
says so under **As first worded**.

## Setup (used by Props 1-4)

One coordinate. Adam with bias correction and ε neglected, weight decay left out (it acts on w, not on m or v):
`m_t = β1 m_{t−1} + (1−β1) g_t`, `v_t = β2 v_{t−1} + (1−β2) g_t²`, step `−η m_t/√v_t`. Write `r = β1/√β2`, assumed
< 1.

**Spike.** A run B0 and its clean twin B\* see the same gradients except at step s, where B0 gets `g + δ`. **Open
loop:** later gradients do not depend on the weights. **Stationary clean v:** B\*'s v equals v̄. Define

    z = δ/√v̄,     x = (1−β2)·dv/v̄   with  dv = (g_s+δ)² − g_s²,     j = steps after s,     q_j = (1 + x β2^j)^(−1/2).

When δ dominates g_s, `x ≈ (1−β2) z²`.

## Prop 1: the spike-response kernel

**Statement.** Under the setup, B0's update minus B\*'s at step s+j is, exactly,

    −η [ (1−β1) β1^j z q_j   +   (q_j − 1) m*_{s+j}/√v̄ ]
         └──── echo ─────┘       └──── stall ────┘

where m\* is B\*'s momentum. If the spike is undone at lag τ with H steps left (j ≤ H), the echo's total displacement,
in units of −η z, is A_mv (undo m+v), A_v (undo v) or A_none (nothing), as given in `coupling.py`. If also the loss is
quadratic in the displacement and the stall is negligible against the echo, then
`R_v = (A_v/A_mv)²` and `π = 1 − (A_none² − A_mv²)/(A_v² − A_mv²)`, with no fitted parameter.

**Proof.** Both recursions are linear in their inputs, so `m_{s+j} = m*_{s+j} + (1−β1) β1^j δ` and
`v_{s+j} = v̄ + (1−β2) β2^j dv = v̄ (1 + x β2^j)`. Divide, subtract `m*_{s+j}/√v̄`, and split. That is the first claim.

Undoing m and v at the top of step s+1+τ removes both terms from step s+1+τ on, so the echo is summed over j ≤ τ:
`A_mv = Σ_{j≤τ} (1−β1) β1^j q_j`. Undoing v alone leaves m's share, with q_j replaced by 1 after τ:
`A_v = A_mv + Σ_{τ<j≤H} (1−β1) β1^j = A_mv + β1^(τ+1) − β1^(H+1)`. Doing nothing gives
`A_none = Σ_{j≤H} (1−β1) β1^j q_j`.

Now a modelling step, not part of the theorem: take Y = κA² (quadratic loss, no stall cross term). With no stall, undo-m leaves the echo's share of the moments as undo-m+v does along δ, so
Y_m = Y_mv. Then `I = Y_none − Y_v − Y_m + Y_mv = Y_none − Y_v`, `E_m = Y_v − Y_mv` and `π = −I/E_m` gives the formula;
`R_v = Y_v/Y_mv`. ∎

**Limits.** "Exact" covers the first display only. With a stall S in the none and undo-m arms, S² cancels in I but the
cross term `2S(A_none − A_mv)` does not; it is small when the spike dominates the coordinate. The quadratic step, and
using one dose x̄ for millions of coordinates, are modelling assumptions (A1-A5 in `README.md`).

## Prop 2: the blind step

**Statement.** Take a spike-dominated coordinate (m\* negligible, `x β2^k ≫ 1`). Its step size |m|/√v at age k is
`(1−β1)/√(1−β2) · r^k`, whatever the spike's size. It crosses a healthy level κ at

    k* = ln( (1−β1) / (κ √(1−β2)) ) / ln(1/r).

With the stationary-noise level `κ = √((1−β1)/(1+β1))` (the RMS of m/√v for independent zero-mean gradients),
`k* = ln C / ln r` with **C = √((1−β2)/(1−β1²)) < 1**. At (0.9, 0.95): C = 0.513, k* = 8.4. At (0.9, 0.999): 25.0.

**Proof.** From Prop 1 with m\* = 0: `|m|/√v = (1−β1) β1^k |z| / √(1 + x β2^k)`, and with `x = (1−β2) z²`

    |m|/√v = (1−β1)/√(1−β2) · r^k · √( xβ2^k / (1 + xβ2^k) ).

The last factor tends to 1 as `xβ2^k → ∞`, leaving no z. Set the rest equal to κ and take logs. For κ: with
independent gradients of variance σ², the stationary variance of m is `σ² (1−β1)/(1+β1)`. Then take v ≈ σ²: that is
an approximation (v fluctuates, and at β2 = 0.95 it averages only about 20 squared gradients). ∎

**Limits.** Size-independence is asymptotic: it needs `x ≫ β2^(−k*)`, about 1.54 at (0.9, 0.95). At finite x the last
factor is below 1 and grows with x, so a small spike crosses earlier. At x = 5 and k = 8 it is 0.88. κ is an average level, not a test: single coordinates scatter around it.

**As first worded:** "k\* = log C / log(β1/√β2)". The formula is right only with C = √((1−β2)/(1−β1²)) ≈ 0.513. It is
**not** the C = 1.165 of the |m| ≤ C√v bound; with that C the right side is negative.

## Prop 3: the ceiling and the knee

**Statement.** For β1 < √β2, the total echo of one spike, `Ψ(z) = Σ_{j≥0} (1−β1) β1^j |z| q_j` with
`x = (1−β2) z²`, in units of η:

1. increases strictly with |z|;
2. satisfies `Ψ(z) ≤ min(|z|, D)`, where `D = (1−β1)/(√(1−β2) (1−r))`;
3. tends to D as |z| → ∞.

D = 5.84 at (0.9, 0.95) and 31.8 at (0.9, 0.999). The two bounds cross at |z| = D, that is at
**x_c = (1−β2) D² = ((1−β1)/(1−r))²**, 1.70 at (0.9, 0.95).

**Proof.** Each term is `(1−β1) β1^j |z| / √(1 + (1−β2) β2^j z²)`, increasing in |z|, which gives 1. Since q_j ≤ 1,
Ψ ≤ (1−β1)|z| Σβ1^j = |z|. Since `q_j ≤ 1/√(xβ2^j)`, each term is at most `(1−β1) r^j/√(1−β2)`, which sums to D. That
gives 2. Each term tends to that bound and is dominated by it, so by dominated convergence Ψ → D. ∎

**Reading.** Below x_c the echo cannot exceed the spike itself (linear regime). Far above x_c it has saturated: a
larger spike, or clipping a large one to a smaller large one, barely changes it.

**Limits.** x_c is **defined here** as the crossing of the two bounds; no source in the repo defines it, and it is not
a sharp transition (Ψ is smooth, about 4.0 at |z| = D). It is a statement about weight displacement. That "below x_c is
benign and above is malignant" for the loss is **not proved**: the loss also depends on curvature along the echo.
The ceiling is not ours: it is a corollary of Patitucci & Mokhtari 2026, Thm 3.3 (PLAN_V8 §5, K7).

## Prop 4: paired shrink (a lemma; its content is claim 2)

A repair lowers v to a target `v' ∈ (0, v]` and picks a new momentum `m'`. Paired shrink picks `m' = m √(v'/v)`.

**Statement.**
1. Paired shrink is the only repair that preserves `m/√v` on every coordinate (the step taken with no new gradient; the
   next real update also contains g and does change). This is close to the definition.
2. It is the only minimiser of `|m' − m|` among repairs that do not raise the normalised momentum,
   `|m'|/√v' ≤ |m|/√v`.
3. So it keeps every bound `|m| ≤ K√v` that held before, and it is scale-equivariant: (m, v, v') → (cm, c²v, c²v')
   maps m' → cm' for c > 0.

**Proof.** 1: multiply `m'/√v' = m/√v` by √v'. 2: the constraint is `|m'| ≤ |m|√(v'/v) =: b`, and b ≤ |m|. The point of
[−b, b] closest to m is `b · sign(m)`, which is paired shrink, and it is unique. 3: `|m'|/√v' = |m|/√v ≤ K`; and
`cm √(c²v'/(c²v)) = c m'`. ∎

**Limits.** Where the target exceeds v (the spiked gradient was smaller than the clean one), claim 2 gives m' = m, the
cap s ≤ 1 used in the code; claim 1 would amplify m, so it applies only when v' ≤ v. v' = 0 gives m' = 0. The result
says nothing about which v' to choose, and nothing about loss: full undo (with a log) does better.

**Prior art** (`docs/research/cycle_1_log.md` §4). The operation is taken: C-DQN's authors' code (2106.15419,
`PopArt_rescale`: m × s, v × s²). Its use as a spike repair was not found.

**As first worded:** "the unique scale-equivariant invariant-preserving repair". That is false: `m' = 0` and clipping m
to `±K√v'` are also scale-equivariant and keep the bound. Uniqueness needs the extra condition in claim 1 or claim 2.

## Prop 5: the 2³ module factorial

Factors: the moments of three disjoint parameter groups, QKV, MLP and LN. Level `a_g = 1` if group g takes (m, v) from
B0 and 0 if from B\*. `Y(a)` is the 300-step held-out loss of the fork started from that hybrid state.

**Groups** (names in `model/nanogpt.py`; a bias, if the config has one, goes with its module): QKV = `attn.c_attn`;
MLP = `mlp.c_fc` and `mlp.c_proj`; LN = `ln_1`, `ln_2`, `ln_f`.

**Fixed for every arm (pre-registered in `docs/research/spec_module_2x3.md`):** the weights w, taken from B0; the
moments of every other parameter (`wte`, which is tied with `lm_head` and counted once, `wpe`, `attn.c_proj`), taken
from B0; the fork step, lag **τ = 0** (the top of the step after the spike, as in the undo arms `U_mv@0`); the data
slots, the RNG state and the LR. τ = 3 is an optional robustness arm. τ = k\* is not used: by the blind step the
moments are healthy again (Prop 2), so a swap there has nothing left to move.

**Statement.** With a deterministic fork (two runs from one state agree bit for bit):
1. each Y(a) is identified by one run, and so is every contrast of the eight: main effects, interactions and Shapley
   shares;
2. the Shapley shares `φ_g = Σ_{S ⊆ G∖g} |S|!(2−|S|)!/3! · (Y(S∪g) − Y(S))` sum to `Y(111) − Y(000)`;
3. each hybrid satisfies `|m| ≤ C√v` coordinate by coordinate, if both parents do (C = 1.165 at (0.9, 0.95)).

**Proof.** 1: the fork is a function of its start state and inputs; all but a are fixed, so the outcome is a function
Y(a) and running setting a observes it (consistency). Forks are separate processes, so one arm's setting cannot reach
another's outcome (no interference between units). The 8 × 8 factorial design matrix is orthogonal up to scale, hence
invertible, and every contrast is linear in the eight Y. 2: for each ordering of the three groups, the marginal gains
telescope to Y(111) − Y(000); φ is their average over the six orderings. 3: each coordinate takes both m and v from the
same parent. ∎

**Limits.** "No interference" is between runs. Modules do affect each other inside a run; that is what the interaction
terms measure. The effects are for one spike, seed and fixed w; other seeds need replication, and a deterministic
contrast can still be chaos-sized, so it is read against the 1-ulp placebo floor. Y(000) is B\* only if w and the other
groups are also B\*'s. The split is between groups of *moments* (m and v together), so it does not separate m-echo from
v-stall. Identification rests on the Δ = 0 gate, which must pass on the platform that runs the factorial; results from
different platforms are not pooled.

**Prior art.** Swapping one component between a clean and a corrupted run is activation patching (Vig et al. 2020;
Meng et al. 2022), and Shapley credit over components is Neuron Shapley (Ghorbani & Zou 2020). What differs here is the
object swapped: optimizer moments, not activations.
