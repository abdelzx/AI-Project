"""Small statistics helpers written by us (no statistics library is needed).

summary()        mean, median, standard deviation, best and worst of a sample
rank_sum_test()  Wilcoxon rank-sum (Mann-Whitney U) test for two samples
"""

import math


def mean(values):
    """Arithmetic mean."""
    return sum(values) / len(values)


def median(values):
    """Middle value (average of the two middle values for an even count)."""
    ordered = sorted(values)
    k = len(ordered)
    mid = k // 2
    if k % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def std_dev(values):
    """Sample standard deviation (divides by k - 1); 0 for a single value."""
    k = len(values)
    if k < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (k - 1))


def summary(values):
    """Dictionary with count, mean, median, std, best (smallest) and worst."""
    values = list(values)
    if not values:
        raise ValueError("summary() needs at least one value.")
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "std": std_dev(values),
        "best": min(values),
        "worst": max(values),
    }


def rank_sum_test(sample_a, sample_b):
    """Two-sided Wilcoxon rank-sum test (normal approximation, tie correction).

    Returns (U, z, p) where U is the Mann-Whitney statistic of sample_a.
    A small p (below 0.05) means the two samples differ significantly.
    The normal approximation is good for samples of about 10 or more.
    """
    na, nb = len(sample_a), len(sample_b)
    if na == 0 or nb == 0:
        raise ValueError("Both samples need at least one value.")
    combined = sorted([(v, 0) for v in sample_a] + [(v, 1) for v in sample_b])
    total = na + nb
    ranks = [0.0] * total
    tie_term = 0.0
    k = 0
    while k < total:
        end = k
        while end + 1 < total and combined[end + 1][0] == combined[k][0]:
            end += 1
        rank = (k + end) / 2.0 + 1.0          # average rank of the tied group
        for idx in range(k, end + 1):
            ranks[idx] = rank
        size = end - k + 1
        tie_term += size ** 3 - size
        k = end + 1
    rank_sum_a = sum(r for r, (_, which) in zip(ranks, combined) if which == 0)
    u_a = rank_sum_a - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    variance = na * nb / 12.0 * ((total + 1) - tie_term / (total * (total - 1)))
    if variance <= 0:
        return u_a, 0.0, 1.0                  # all values equal
    diff = u_a - mu
    correction = 0.5 if diff > 0 else (-0.5 if diff < 0 else 0.0)
    z = (diff - correction) / math.sqrt(variance)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return u_a, z, min(1.0, p)
