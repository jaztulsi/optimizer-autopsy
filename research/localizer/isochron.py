"""Date an old gradient spike from one Adam checkpoint, with no log. Derivation: docs/research/MASTER_DISCOVERY_PLAN.md.

After a spike of size h, m keeps (1-b1) b1^t h and v keeps (1-b2) b2^t h^2. The ratio of the two leftovers,
R(t) = (1-b1)^2/(1-b2) * (b1^2/b2)^t, depends on the age t and not on h, so it is a clock. Age 0 is the state right
after the spiked step. Healthy coordinates have E[m^2] = KAPPA * sigma^2 and E[v] = sigma^2, if their gradients are
independent zero-mean noise. A real model breaks that in part: check the clean twin before trusting a date.
"""

import math

# ponytail: one constant. On 200 clean states of 1-layer toy GPTs (beta2 = 0.95) the smaller of the two excesses never
# passed 1.4, so 2 leaves a margin. A real model needs its own number, read from its own clean checkpoints.
MIN_EXCESS = 2.0


def kappa(b1):
    return (1 - b1) / (1 + b1)


def ratio(age, b1, b2):
    """R(age): leftover m^2 over leftover v."""
    return (1 - b1) ** 2 / (1 - b2) * (b1**2 / b2) ** age


def blind_age(b1, b2):
    """The age at which a spike of any size leaves RMS |m|/sqrt(v) at its healthy value: R(age) = KAPPA."""
    return math.log(kappa(b1) / ratio(0, b1, b2)) / math.log(b1**2 / b2)


def excess(m, v, g2, b1):
    """How far m^2 and v stand above their healthy levels, in units of those levels. Near 0 on a healthy state but not
    at 0: gradients drift during training, so a clean run shows some excess too."""
    s = g2.sum()
    return float((m**2).sum() / (kappa(b1) * s)) - 1, float(v.sum() / s) - 1


def date(m, v, g2, b1, b2, min_excess=MIN_EXCESS):
    """Age in steps from a checkpoint's (m, v) and g2, the mean squared gradient of a few fresh batches. NaN unless
    m^2 and v both exceed their healthy level by `min_excess` times that level. NaN means "no spike that can be dated",
    which a healthy state gives, and so does a spike that is too small or too old."""
    return date_from_excess(*excess(m, v, g2, b1), b1, b2, min_excess)


def date_from_excess(em, ev, b1, b2, min_excess=MIN_EXCESS):
    """`date` from the two excesses alone. `min_excess` must be >= 0, or the log can see a negative ratio."""
    if not (em > min_excess and ev > min_excess):
        return math.nan
    return math.log(kappa(b1) * em / ev / ratio(0, b1, b2)) / math.log(b1**2 / b2)


def shock_null(m, v, age, b1, b2):
    """v with the share of a spike of the given age cancelled, whatever its size. Needs no log, but no coordinate is
    safe alone (the result is clamped at 0), and it has a pole at `blind_age`."""
    r = ratio(age, b1, b2)
    return ((v - m**2 / r) / (1 - kappa(b1) / r)).clamp_min(0)


def weight_push(m, g2, age, b1, b2):
    """How far the spike pushed each weight so far, in units of the LR, from the checkpoint alone."""
    h = m.abs() / ((1 - b1) * b1**age)
    x = (1 - b2) * h**2 / g2
    return h / g2.sqrt() * sum((1 - b1) * b1**j / (1 + x * b2**j).sqrt() for j in range(age + 1))
