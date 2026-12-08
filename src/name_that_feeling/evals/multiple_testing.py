"""Multiple-testing correction for a family of comparisons read together.

A figure that marks which of many differences are "real" runs one test per cell, so at a
5% threshold per test some cells pass by chance alone. The Benjamini-Hochberg procedure
controls the false discovery rate instead: among the cells it lets through, the expected
share that are false positives is at most the chosen rate. It holds when the tests are
independent or positively dependent, which covers differences that share one reference.

Both functions are pure: they take numbers and return numbers, with no I/O.
"""

from __future__ import annotations

import math


def normal_p_value(estimate: float, ci: tuple[float, float] | list[float], *, z: float = 1.96) -> float:
    """Two-sided p-value of ``estimate`` against zero, recovered from its normal interval.

    ``ci`` is the symmetric interval ``estimate ± z * se`` (``z`` = 1.96 for a 95%
    interval), so the standard error is its width over ``2 * z``. An interval of zero
    width carries no sampling variation: the p-value is then 1 for an estimate of zero
    and 0 for any other.
    """
    se = (ci[1] - ci[0]) / (2 * z)
    if se <= 0:
        return 1.0 if estimate == 0 else 0.0
    return math.erfc(abs(estimate / se) / math.sqrt(2))


def benjamini_hochberg(p_values: list[float], *, fdr: float = 0.05) -> list[bool]:
    """Which of ``p_values`` survive Benjamini-Hochberg at false discovery rate ``fdr``.

    The p-values are ranked from smallest to largest; with ``m`` of them, the largest
    rank ``k`` whose p-value is at most ``fdr * k / m`` sets the cut, and every p-value
    ranked at or below ``k`` passes. Returns one flag per input, in input order.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    cut = 0
    for rank, i in enumerate(order, start=1):
        if p_values[i] <= fdr * rank / m:
            cut = rank
    passes = [False] * m
    for i in order[:cut]:
        passes[i] = True
    return passes
