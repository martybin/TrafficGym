"""Explicit stable local-observation encoding, including masks, for DQN."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from trafficgym.environments.observations import EGO_FEATURES, Observation
from trafficgym.vehicles.sensors import NEIGHBOR_FEATURES

KEYS = ("ego", "neighbors", "neighbor_mask", "lidar", "lidar_mask")


@dataclass(frozen=True, slots=True)
class ObservationEncoder:
    neighbors: int = 8
    rays: int = 32

    def __post_init__(self) -> None:
        for value in (self.neighbors, self.rays):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Observation dimensions must be nonnegative integers")

    @property
    def size(self) -> int:
        return len(EGO_FEATURES) + self.neighbors * (len(NEIGHBOR_FEATURES) + 1) + self.rays * 2

    @property
    def signature(self) -> str:
        schema = (KEYS, EGO_FEATURES, NEIGHBOR_FEATURES, self.neighbors, self.rays)
        return hashlib.sha256(json.dumps(schema).encode()).hexdigest()

    def encode(self, observation: Observation) -> NDArray[np.float32]:
        shapes = (
            (len(EGO_FEATURES),),
            (self.neighbors, 6),
            (self.neighbors,),
            (self.rays,),
            (self.rays,),
        )
        if set(observation) != set(KEYS):
            raise ValueError("Observation keys do not match the saved DQN schema")
        vectors = []
        for key, shape in zip(KEYS, shapes, strict=True):
            value = observation[key]
            dtype = np.bool_ if key.endswith("mask") else np.float32
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid observation shape/dtype/values: {key}")
            if np.any(value < -1) or np.any(value > 1):
                raise ValueError(f"Unnormalized observation: {key}")
            vectors.append(value.astype(np.float32).reshape(-1))
        return np.concatenate(vectors).astype(np.float32, copy=False)
