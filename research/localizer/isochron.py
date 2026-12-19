"""Date an old gradient spike from one Adam checkpoint, with no log. Derivation: docs/research/MASTER_DISCOVERY_PLAN.md.

After a spike of size h, m keeps (1-b1) b1^t h and v keeps (1-b2) b2^t h^2. The ratio of the two leftovers,
R(t) = (1-b1)^2/(1-b2) * (b1^2/b2)^t, depends on the age t and not on h, so it is a clock. Age 0 is the state right
after the spiked step. Healthy coordinates have E[m^2] = KAPPA * sigma^2 and E[v] = sigma^2, if their gradients are
independent zero-mean noise. A real model breaks that in part: check the clean twin before trusting a date.
"""

import math


def kappa(b1):
    return (1 - b1) / (1 + b1)


def ratio(age, b1, b2):
    """R(age): leftover m^2 over leftover v."""
    return (1 - b1) ** 2 / (1 - b2) * (b1**2 / b2) ** age


def blind_age(b1, b2):
    """The age at which a spike of any size leaves RMS |m|/sqrt(v) at its healthy value: R(age) = KAPPA."""
    return math.log(kappa(b1) / ratio(0, b1, b2)) / math.log(b1**2 / b2)


def date(m, v, g2, b1, b2):
    """Age in steps from a checkpoint's (m, v) and g2, the mean squared gradient of a few fresh batches. NaN when
    there is no excess in both m and v, which is the answer expected for a healthy state."""
    dm, dv = float((m**2 - kappa(b1) * g2).sum()), float((v - g2).sum())
    if not (dm > 0 and dv > 0):
        return math.nan
    return math.log(dm / dv / ratio(0, b1, b2)) / math.log(b1**2 / b2)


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
