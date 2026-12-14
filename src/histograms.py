"""Equi-depth histograms and selectivity estimation.

A column's true distribution is known to the *benchmark harness* (so we can
measure estimation error honestly), but the optimiser only ever sees the
histogram built from a finite sample -- exactly the information a real
database would have after ANALYZE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORM = NormalDist()


@dataclass(frozen=True)
class Distribution:
    """Analytic distribution of one synthetic column.

    kind: 'uniform' | 'normal' | 'exponential'
    params: uniform (lo, hi); normal (mu, sigma); exponential (shift, scale)
    """

    kind: str
    params: tuple[float, float]

    def cdf(self, x: float) -> float:
        if self.kind == "uniform":
            lo, hi = self.params
            return min(1.0, max(0.0, (x - lo) / (hi - lo)))
        if self.kind == "normal":
            mu, sigma = self.params
            return _NORM.cdf((x - mu) / sigma)
        if self.kind == "exponential":
            shift, scale = self.params
            if x <= shift:
                return 0.0
            return 1.0 - math.exp(-(x - shift) / scale)
        raise ValueError(self.kind)

    def quantile(self, p: float) -> float:
        p = min(0.999999, max(1e-9, p))
        if self.kind == "uniform":
            lo, hi = self.params
            return lo + p * (hi - lo)
        if self.kind == "normal":
            mu, sigma = self.params
            return mu + sigma * _NORM.inv_cdf(p)
        if self.kind == "exponential":
            shift, scale = self.params
            return shift - scale * math.log(1.0 - p)
        raise ValueError(self.kind)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.kind == "uniform":
            lo, hi = self.params
            return rng.uniform(lo, hi, n)
        if self.kind == "normal":
            mu, sigma = self.params
            return rng.normal(mu, sigma, n)
        if self.kind == "exponential":
            shift, scale = self.params
            return shift + rng.exponential(scale, n)
        raise ValueError(self.kind)

    @property
    def domain(self) -> tuple[float, float]:
        """Practical domain used for distinct-value density estimates."""
        return self.quantile(0.0005), self.quantile(0.9995)


class EquiDepthHistogram:
    """Equi-depth (equal-height) histogram built from a sample.

    Each bucket holds approximately the same number of sampled rows.
    Selectivity inside a bucket is estimated by linear interpolation,
    i.e. values are assumed uniformly spread within the bucket.
    """

    def __init__(self, boundaries: np.ndarray, ndistinct: int):
        if len(boundaries) < 2:
            raise ValueError("need at least two boundaries")
        if np.any(np.diff(boundaries) < 0):
            raise ValueError("boundaries must be non-decreasing")
        self.boundaries = np.asarray(boundaries, dtype=float)
        self.ndistinct = max(1, int(ndistinct))
        self.n_buckets = len(boundaries) - 1

    @classmethod
    def build(cls, dist: Distribution, ndistinct: int,
              rng: np.random.Generator, n_buckets: int = 20,
              sample_size: int = 20_000) -> "EquiDepthHistogram":
        sample = dist.sample(rng, sample_size)
        qs = np.linspace(0.0, 1.0, n_buckets + 1)
        boundaries = np.quantile(sample, qs)
        # Guarantee strictly increasing boundaries for interpolation.
        for i in range(1, len(boundaries)):
            if boundaries[i] <= boundaries[i - 1]:
                boundaries[i] = boundaries[i - 1] + 1e-9
        return cls(boundaries, ndistinct)

    def cdf(self, x: float) -> float:
        """Estimated fraction of rows with value <= x."""
        b = self.boundaries
        if x <= b[0]:
            return 0.0
        if x >= b[-1]:
            return 1.0
        idx = int(np.searchsorted(b, x, side="right")) - 1
        idx = min(idx, self.n_buckets - 1)
        width = b[idx + 1] - b[idx]
        frac_in_bucket = 0.0 if width <= 0 else (x - b[idx]) / width
        return (idx + frac_in_bucket) / self.n_buckets

    def range_selectivity(self, lo: float | None, hi: float | None) -> float:
        upper = 1.0 if hi is None else self.cdf(hi)
        lower = 0.0 if lo is None else self.cdf(lo)
        return min(1.0, max(0.0, upper - lower))

    def equality_selectivity(self, x: float) -> float:
        """Density-aware equality estimate.

        The bucket containing x holds ~1/n_buckets of the rows.  Assuming
        distinct values are spread uniformly over the domain, the number
        of distinct values in that bucket is ndistinct * (bucket width /
        domain width), so one value's share is the bucket row fraction
        divided by that count.  For a uniform column this reduces to the
        textbook 1/ndistinct; for skewed columns, values in dense regions
        correctly get a larger estimate.
        """
        b = self.boundaries
        domain_width = b[-1] - b[0]
        if domain_width <= 0:
            return 1.0 / self.ndistinct
        if x < b[0] or x > b[-1]:
            return 0.5 / self.ndistinct  # out-of-range value: rare
        idx = int(np.searchsorted(b, x, side="right")) - 1
        idx = min(max(idx, 0), self.n_buckets - 1)
        bucket_width = max(b[idx + 1] - b[idx], 1e-12)
        distinct_in_bucket = self.ndistinct * bucket_width / domain_width
        sel = (1.0 / self.n_buckets) / distinct_in_bucket
        return min(0.5, max(1e-9, sel))


# --------------------------------------------------------------------------
# Predicates
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Predicate:
    """A single-column predicate:  column OP value  (or BETWEEN)."""

    table: str
    column: str
    op: str  # '=', '<', '<=', '>', '>=', 'between'
    value: float
    value2: float | None = None

    def __str__(self) -> str:
        if self.op == "between":
            return f"{self.table}.{self.column} BETWEEN {self.value:.2f} AND {self.value2:.2f}"
        return f"{self.table}.{self.column} {self.op} {self.value:.2f}"

    def estimated_selectivity(self, hist: EquiDepthHistogram) -> float:
        if self.op == "=":
            return hist.equality_selectivity(self.value)
        if self.op in ("<", "<="):
            return hist.range_selectivity(None, self.value)
        if self.op in (">", ">="):
            return hist.range_selectivity(self.value, None)
        if self.op == "between":
            return hist.range_selectivity(self.value, self.value2)
        raise ValueError(self.op)

    def true_selectivity(self, dist: Distribution, ndistinct: int) -> float:
        if self.op == "=":
            # True density at x times the width of one distinct value.
            lo, hi = dist.domain
            eps = (hi - lo) / max(ndistinct, 1)
            return min(1.0, max(0.0, dist.cdf(self.value + eps / 2)
                                - dist.cdf(self.value - eps / 2)))
        if self.op in ("<", "<="):
            return dist.cdf(self.value)
        if self.op in (">", ">="):
            return 1.0 - dist.cdf(self.value)
        if self.op == "between":
            return max(0.0, dist.cdf(self.value2) - dist.cdf(self.value))
        raise ValueError(self.op)


def combine_and(selectivities: list[float]) -> float:
    """AND under the independence assumption."""
    out = 1.0
    for s in selectivities:
        out *= min(1.0, max(0.0, s))
    return out


def combine_or(selectivities: list[float]) -> float:
    """OR under the independence assumption: 1 - prod(1 - s_i)."""
    out = 1.0
    for s in selectivities:
        out *= 1.0 - min(1.0, max(0.0, s))
    return 1.0 - out
