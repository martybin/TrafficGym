"""Statistical denominators, empty samples, Wilson endpoints, and seed separation."""

import math

import pytest

from trafficgym.evaluation.scenarios import EVALUATION_SEEDS, ROUTES, make_scenarios
from trafficgym.evaluation.statistics import mean_estimate, rate_estimate


def test_mean_uncertainty_and_undefined_empty_or_singleton_samples() -> None:
    empty = mean_estimate([])
    assert empty.count == 0 and empty.mean is None and empty.standard_error is None
    single = mean_estimate([4])
    assert single.mean == 4 and single.standard_deviation is None and single.standard_error is None
    pair = mean_estimate([1, 3])
    assert pair.mean == 2 and pair.standard_deviation == pytest.approx(math.sqrt(2))
    assert pair.standard_error == pytest.approx(1)
    with pytest.raises(ValueError):
        mean_estimate([math.nan])


def test_wilson_interval_has_uncertainty_at_zero_and_all_success() -> None:
    zero, all_success, middle = rate_estimate(0, 10), rate_estimate(10, 10), rate_estimate(5, 10)
    assert zero.rate == 0 and zero.ci95_low == pytest.approx(0, abs=1e-15)
    assert zero.ci95_high == pytest.approx(0.2775327998628892)
    assert all_success.ci95_low == pytest.approx(1 - zero.ci95_high)
    assert all_success.ci95_high == pytest.approx(1)
    assert middle.ci95_low < 0.5 < middle.ci95_high
    assert middle.ci95_low == pytest.approx(1 - middle.ci95_high)


@pytest.mark.parametrize("count,total", [(-1, 10), (11, 10), (0, 0), (True, 1)])
def test_invalid_rate_counts_are_rejected(count: int, total: int) -> None:
    with pytest.raises(ValueError):
        rate_estimate(count, total)


def test_manifest_covers_all_routes_with_independent_policy_seeds() -> None:
    scenarios = make_scenarios()
    assert tuple(item.seed for item in scenarios) == EVALUATION_SEEDS
    assert {(item.origin, item.destination) for item in scenarios} == set(ROUTES)
    assert all(item.policy_seed != item.seed for item in scenarios)
    assert scenarios == make_scenarios()
    by_seed = {item.seed: item for item in make_scenarios(tuple(reversed(EVALUATION_SEEDS)))}
    assert all(item == by_seed[item.seed] for item in scenarios)
    assert scenarios[3] == make_scenarios((EVALUATION_SEEDS[3],))[0]


@pytest.mark.parametrize("seeds", [(), (10000, 10000), (0,), (-1,), (True,)])
def test_invalid_or_leaking_evaluation_seeds_are_rejected(seeds: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        make_scenarios(seeds)
