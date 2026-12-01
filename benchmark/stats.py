"""
Statistical helpers: bootstrap confidence intervals and a paired McNemar test.

The design plan requires every accuracy number to carry a 95% bootstrap CI, and paired
comparisons (same questions answered by every system) to use paired tests — McNemar for
correct/wrong outcomes. Pure-Python, no scipy/numpy dependency.
"""

import math
import random
from typing import List, Optional, Sequence, Tuple


def bootstrap_ci(
    values: Sequence[float],
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 1234,
) -> Tuple[float, float, float]:
    """Mean of ``values`` with a bootstrap confidence interval.

    Returns ``(mean, low, high)``. With no values returns ``(nan, nan, nan)``; with one
    value the CI collapses to that value. Resampling is seeded for reproducibility.
    """
    vals = [float(v) for v in values if v is not None and v == v]  # drop None/NaN
    n = len(vals)
    if n == 0:
        nan = float("nan")
        return nan, nan, nan
    mean = sum(vals) / n
    if n == 1:
        return mean, vals[0], vals[0]

    rng = random.Random(seed)
    means = []
    for _ in range(num_resamples):
        resample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(resample) / n)
    means.sort()
    lo_idx = int((1 - confidence) / 2 * num_resamples)
    hi_idx = int((1 + confidence) / 2 * num_resamples) - 1
    lo_idx = max(0, min(lo_idx, num_resamples - 1))
    hi_idx = max(0, min(hi_idx, num_resamples - 1))
    return mean, means[lo_idx], means[hi_idx]


def mcnemar(
    correct_a: Sequence[bool], correct_b: Sequence[bool]
) -> Tuple[int, int, Optional[float]]:
    """Paired McNemar test on two systems' correct/wrong outcomes over the same items.

    Returns ``(b, c, p_value)`` where:
      * ``b`` = count where A correct, B wrong,
      * ``c`` = count where A wrong, B correct,
      * ``p_value`` = two-sided p from the McNemar statistic (continuity-corrected chi-square
        with 1 dof), or None if b+c == 0 (no discordant pairs, systems tied item-for-item).

    The p-value uses a chi-square survival approximation computed with the regularized
    gamma function (pure Python), adequate for report-level significance checks.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have the same length (paired).")
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if (not a) and bb)
    n = b + c
    if n == 0:
        return b, c, None
    # Continuity-corrected McNemar statistic ~ chi-square with 1 dof.
    stat = (abs(b - c) - 1) ** 2 / n
    p = _chi2_sf_1df(stat)
    return b, c, p


def _chi2_sf_1df(x: float) -> float:
    """Survival function (1 - CDF) of chi-square with 1 dof via the error function."""
    if x <= 0:
        return 1.0
    # For 1 dof, P(X > x) = erfc(sqrt(x/2)).
    return math.erfc(math.sqrt(x / 2.0))


def accuracy_with_ci(
    correct_flags: Sequence[bool], num_resamples: int = 1000
) -> Tuple[float, float, float]:
    """Accuracy (fraction correct) with a bootstrap 95% CI."""
    return bootstrap_ci([1.0 if f else 0.0 for f in correct_flags], num_resamples=num_resamples)
