# Phases 3 and 4: five foreign operators, then six claims

19 Dec 2026. All formulas are derived by hand. **Nothing here has been run.** "Not found" always means "not found in
the searches done", not "new".

## Notation used throughout

A shock hits at step s with gradient h (the gradient actually applied, so clipped spikes count). The state is read
τ steps later (τ = 0 is right after the shocked step). On one coordinate the normal gradient has mean zero and
variance σ².

- a(τ) = (1−β1)² β1^(2τ): how much of h² is left in m².
- b(τ) = (1−β2) β2^τ: how much of h² is left in v.
- κ = (1−β1)/(1+β1): the healthy value of m²/v. It is 0.0526 at β1 = 0.9.

Two facts follow directly from the Adam update, for any h:

    E[m²] = κσ² + a(h² − σ²)
    E[v]  =  σ² + b(h² − σ²)                                                            (1)

## Phase 3: one operator per field

The problem in neutral words: *a container keeps two running totals of a stream. One bad item went in. Remove that
item from both totals without removing any good items, when nobody wrote down the item.*

| Field | Foreign mechanism, with its own detail | Operator for our problem |
|---|---|---|
| 1. Glass physics | In the Kovacs experiment, a glass is brought to a state where its volume equals the equilibrium volume, yet it then moves away again. One matching number does not mean equilibrium, because the glass has a spread of relaxation times. | **Crossing operator.** r(τ)² = E[m²]/(κE[v]) = [1 + (a/κ)X]/[1 + bX], X = h²/σ² − 1. It equals 1 when a = κb, for every X. Use that one age as the reading at which a healthy-looking ratio proves nothing. |
| 2. Fault-tolerant control | A failed actuator is not repaired in flight. The controller re-allocates the commands of the healthy actuators so that their sum cancels the fault. | **Order allocation.** Let G_t = 1/√v_t be the known gain. Choose the permutation π of the next K batches that minimizes ‖e_w − η Σ_t (G_t − Ḡ) g_π(t)‖, where e_w is the shock's push on the weights. Only the order changes. |
| 3. Synaptic memory | Hippocampal "time cells" hold many decay rates at once, which is a Laplace transform of the past. Inverting it gives *when*, not only *what*. | **Age deletion.** With two second-moment averages, E_β(shock) = (1−β) β^τ c. Two decays give τ and c, then E_β ← E_β − (1−β) β^τ c removes that age from both. |
| 4. Clearinghouses | When a member defaults, close-out netting replaces all future payments by one net payment now. The debt is neither rolled forward nor forgotten. | **Netting.** The momentum still owes the weights η·β1/(1−β1)·m/√v. Either pay it now and set m = 0, or cancel the shock's entry h. A change of beta is only a new payment plan. |
| 5. Seismology and geochronology | Rb–Sr isochrons date a rock with no record of its birth: samples with different starting amounts fall on one line, and the slope is the age. GPS uses the same trick to cancel the ionosphere with two frequencies. | **Shock-null combination.** From (1), with R = a/b: σ̂² = (v − m²/R) / (1 − κ/R). The h² terms cancel exactly in expectation, for any h. No log, no v̄ and no new gradient are used. |

How far the field 5 operator goes, so it is not oversold:

- Its noise grows with the shock, about 2√κ · (b/√a) · hσ / |1 − κ/R|. At τ = 0 and β2 = 0.95, a shock of h = 100σ
  leaves an error of about 31σ² where the contamination was 500σ² (94% removed). At h = 30σ it is 9σ² against 45σ².
- It needs the age τ, from a known spike step or from C1. It is 0/0 at the crossing age of field 1, where R = κ. At that
  one age the averages of m² and v carry the same message, so no rule built on those two averages can separate the shock.
  After the crossing, fresh gradients are the better source of σ².
- At β2 = 0.999 the usable window is about 25 steps and the error is far smaller (κ/R = 0.005 at τ = 0).
- When R = 1 (τ = 11 at β2 = 0.999) the numerator is v − m², which is centered RMSProp. So centered RMSProp is the
  right eraser at one age only.

---

## Phase 4: the claims

Seven claims. C6 turned out to overlap our own plan, so C7 was added.

### C1. Isochron dating: one checkpoint names the step that poisoned it

**Core mechanism.** Breaks A1. In geochronology the slope of one quantity against another gives the age, and the
unknown starting amounts do not matter. In Adam, m² and v are two such quantities with different decay rates. From
(1), over all shocked coordinates,

    (E[m²] − κσ²) / (E[v] − σ²) = a/b = R0 · ρ^τ,   R0 = (1−β1)²/(1−β2),   ρ = β1²/β2     (2)

and h cancels. The age is τ̂ = ln(R̂/R0)/ln ρ. Here σ² comes from a few fresh batches. The coordinates may each have a
different h; they all lie on one line.

**The claim.** One saved Adam checkpoint, with no log, detector, gradient history or earlier snapshot, gives the step
at which a past shock hit to within ±1, its size on each coordinate, and the push it gave the weights. This holds for
shocks up to about 50 steps old at z = 100 and β2 = 0.95.

**Why it sounds unreasonable.** An average is supposed to destroy timing. One average does. Two averages of the same
stream with different decay rates do not: their ratio is a clock, and (2) is exact for any h.

- Precision: a relative slope error of 10% is 0.63 step at β2 = 0.95 and 0.48 step at β2 = 0.999.
- Horizon: the date is readable while z²(1−β1)²β1^(2τ) > 3κ√(2/n). For z = 100 and n = 10⁵ shocked coordinates that
  is about 56 steps. A 10% error in κ cuts it to about 47.
- Weight push, once h and τ are known, in closed form (frozen background, shock term only):
  η·(h/σ)·Σ_{j=0..τ} (1−β1)β1^j / √(1 + xβ2^j), x = (1−β2)h²/σ².

**New diagnostic.** Plot m² − κσ̂² against v − σ̂² for one checkpoint. A single shock gives a straight line through the
origin whose slope is its age. Two shocks give a fan. The scatter around the line, divided by its expected noise (the
MSWD of geochronology), says whether there was one event or several.

**Where it fails.** Two shocks that hit all coordinates in the same proportion give a clean line with a wrong age. If
the spike makes the next gradients larger too, the age is an effective one. Persistent mean gradients raise κ, so κ
has to be calibrated on healthy layers.

### C2. The blind step: at age 8.4 the size of the spike does not matter

**Core mechanism.** Breaks A2 and A3. This is the Kovacs crossing. From field 1, r(τ) = 1 at a = κb for every dose:

    τ* = ln(κ/R0)/ln ρ = 8.4 steps at β2 = 0.95,   25.0 steps at β2 = 0.999                (3)

**The claim.** In an Adam run, the typical step size |m|/√v of the shocked coordinates returns to its healthy value at
the same age for every spike size. Before τ* they move too far, and after τ* too little. At τ* itself m and v are both
still wrong.

**Why it sounds unreasonable.** We expect a 100σ spike to look worse than a 10σ spike at every moment. But the dose
enters numerator and denominator as the same factor X, so where the two weights match, X cancels. For a large dose the
ratio starts at √(R0/κ) = 1.95 and is down to about 0.40 at age 20.

**New diagnostic.** Curves of r(τ) for different doses all cross at one point (chemists call it an isosbestic point).
A detector built on g²/v, |m|/√v or update size that samples near τ* reports "healthy" for any dose. So a run judged
by update size can be declared recovered while its state is at its most misleading.

**Where the blindness ends.** Only the average is blind. At τ* a strongly shocked coordinate has |m|/√v close to √κ for
any h, while healthy coordinates are spread like a Gaussian. So the kurtosis of m/√v over the coordinates is near 1 for
shocked rows and near 3 for healthy ones. Looking at the shape, not the size, sees the shock at the blind step too.

### C3. The antidote is already in the queue

**Core mechanism.** Breaks A4. From field 2: after a spike the gains G_t = 1/√v_t change in a known way. The same batches
in a different order therefore move the weights by a different amount, Σ(G_t − Ḡ)g_π(t). That difference is a
control input that was there all along.

**The claim.** Reordering the next K batches, with the same batches in total and no edit to w, m, v or the LR, removes
a measurable part of a spike's weight damage, and a random reorder does not.

**Why it sounds unreasonable.** Data order is normally treated as noise to average out. Under constant gains the sum of
K gradients does not depend on order, so the effect would be zero. Adam's gains are not constant after a shock, and
that is exactly when the order has leverage.

**New diagnostic.** The leverage of data order, measured as the spread of final loss over random orders, should jump
right after a spike and decay at the rate of v.

### C4. The training scar: paired pulses

**Core mechanism.** Breaks A7. Neuroscientists find hidden synaptic state by giving two identical pulses and comparing
the responses. The paired-pulse ratio is PPR = (response to pulse 2 in a previously shocked run) / (response to the
same pulse in its clean twin).

**The claim.** After loss, m and v have all returned to the clean twin's values within noise, PPR is still different
from 1, and it varies systematically with the direction of the first shock.

**Why it sounds unreasonable.** If loss, m and v match, the two runs look identical. But loss is one number and w has
millions. The second pulse reads H(w)·δ along the shock direction, which the loss level does not fix.

**New diagnostic.** PPR against the delay between pulses. While v is still inflated, PPR < 1 (protection, already
published). The claim is about what is left when that is over.

### C5. The Laplace timeline: make the optimizer's memory addressable by age

**Core mechanism.** Breaks A5. Replace the single v by K ≥ 2 averages with different decays. Together they sample the
Laplace transform of the past g² stream, and one age can be deleted later by the field 3 operator.

**The claim.** Two second-moment averages allow exact deletion of one unlogged shock at any later time, at a memory
cost of one extra tensor, with the age found from the state itself.

**Why it sounds unreasonable.** An extra average looks like more smoothing. It is actually the missing equation: two
unknowns (τ, c) need two averages. The hard part is noise. Inverting a Laplace transform is badly conditioned, so this
works for one or two shocks and not for a full history.

**New diagnostic.** The ratio of two v's on a shocked row drifts at the fixed rate ln(β_a/β_b) per step. Ordinary
drift of the loss landscape has no reason to follow that rate.

### C6. Every beta is a payment plan

**Overlap found after writing: the ceiling is not ours.** PLAN_V8 §5 already lists 5.84η as K7, a corollary of Theorem 3.3
in Patitucci & Mokhtari (2602.10204), with verdict PARTIAL. What is not in that entry is the reading below: more momentum
raises the ceiling, and no later change of beta cancels the debt. That is too little for a top claim.

**Core mechanism.** Breaks A6. From field 4. Any linear average with weights summing to 1 pays the whole shock into the
weights: Σ_j(1−β1)β1^j = 1 for every β1. Adam adds one twist. The same shock also inflates v, which discounts the
payments, and the discount runs out at rate √β2. Summing,

    total push as h → ∞  =  η/√(1−β2) · (1−β1)/(1 − β1/√β2),   finite only if β1 < √β2     (4)

**The claim.** The weight damage from one arbitrarily large gradient has a fixed ceiling per coordinate: 5.8η at
(0.9, 0.95) and 32η at (0.9, 0.999). It is 4.5η with no momentum at β2 = 0.95 and about 28η at β1 = 0.97. So *more
smoothing means more damage*, and changing beta after the shock cannot cancel the debt.

**Why it sounds unreasonable.** Momentum is meant to smooth outliers away. With a fixed denominator it neither helps
nor hurts. With Adam's denominator it hurts, because late payments arrive after v has begun to forget the shock.

**New diagnostic.** Weight displacement per coordinate against shock size is flat for large shocks, at a height set
only by (β1, β2, η). The classic convergence condition β1² < β2 appears as the border between bounded and unbounded
damage from a single step, and it is also the condition ρ < 1 that makes the clock in C1 run forward.

### C7. Shock-null erasure: Adam already stores what is needed to clean v

**Core mechanism.** Breaks A1 and A5. From field 5. GPS receivers remove an ionosphere delay of unknown size by combining
two frequencies that feel it in a known ratio. Here m² and v feel the shock in the known ratio R = R0·ρ^τ, so

    σ̂² = (v − m²/R) / (1 − κ/R)                                                                    (5)

contains no h² term in expectation, for any h.

**The claim.** Given only the age of a shock, v can be cleaned from (m, v) alone. No log, no saved v̄ and no fresh
gradient is needed, and the size and direction of the shock are never estimated. At the blind step of C2 the same
operation is impossible for any rule built on the averages of m² and v.

**Why it sounds unreasonable.** m and v look like two damaged copies of the same stream, so both seem useless as
evidence. But they are damaged in a fixed proportion, and two wrong numbers with a known ratio of errors give one right
number.

**New diagnostic.** The error of σ̂² against age has a pole at τ* and is small on both sides close to the shock. Ordinary
noise has no reason to produce a pole at 8.4 or 25.0 steps.

**Where it fails.** Its noise grows with the shock (see field 5), so at β2 = 0.95 it removes about 80 to 94% and not all.
A few fresh batches will often estimate σ² better. It is the only option when fresh gradients cannot be trusted or
bought, for example on an archived checkpoint with no data.
