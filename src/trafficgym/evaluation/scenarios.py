"""Explicit evaluation manifests with a separate reserved training-seed set."""

from collections.abc import Sequence
from dataclasses import dataclass

from trafficgym.roads.roundabout import ARMS

TRAINING_SEEDS = tuple(range(10))
EVALUATION_SEEDS = tuple(range(10_000, 10_012))
ROUTES = tuple(
    (origin, destination) for origin in ARMS for destination in ARMS if origin != destination
)


@dataclass(frozen=True, slots=True)
class EvaluationScenario:
    seed: int
    policy_seed: int
    origin: str
    destination: str


def make_scenarios(
    seeds: Sequence[int] = EVALUATION_SEEDS,
    *,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
) -> tuple[EvaluationScenario, ...]:
    seeds = tuple(seeds)
    training_seeds = tuple(training_seeds)
    for seed in (*seeds, *training_seeds):
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Seeds must be nonnegative integers")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be nonempty and unique")
    if len(set(training_seeds)) != len(training_seeds):
        raise ValueError("Reserved training seeds must be unique")
    if set(seeds) & set(training_seeds):
        raise ValueError("Evaluation and reserved training seeds must be disjoint")
    return tuple(
        EvaluationScenario(
            seed, 1_000_000 + seed, *ROUTES[(seed - EVALUATION_SEEDS[0]) % len(ROUTES)]
        )
        for seed in seeds
    )
