"""Small-sample summaries without hiding failures or undefined successful times."""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from trafficgym.core.geometry import finite


@dataclass(frozen=True, slots=True)
class MeanEstimate:
    count: int
    mean: float | None
    standard_deviation: float | None
    standard_error: float | None


def mean_estimate(values: Sequence[float]) -> MeanEstimate:
    for value in values:
        finite(value, "sample")
    if not values:
        return MeanEstimate(0, None, None, None)
    deviation = statistics.stdev(values) if len(values) > 1 else None
    return MeanEstimate(
        len(values),
        statistics.mean(values),
        deviation,
        deviation / math.sqrt(len(values)) if deviation is not None else None,
    )


@dataclass(frozen=True, slots=True)
class RateEstimate:
    count: int
    total: int
    rate: float
    ci95_low: float
    ci95_high: float


def rate_estimate(count: int, total: int) -> RateEstimate:
    """Two-sided 95% Wilson score interval, including zero/all-success samples."""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (count, total)):
        raise ValueError("Event/sample counts must be integers")
    if not 0 <= count <= total or total <= 0:
        raise ValueError("Require 0 <= count <= total and positive total")
    z = statistics.NormalDist().inv_cdf(0.975)
    rate = count / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return RateEstimate(count, total, rate, max(0.0, center - margin), min(1.0, center + margin))
