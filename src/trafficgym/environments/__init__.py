"""Optional Gymnasium registration; importing trafficgym alone does not import Gymnasium."""

from gymnasium.envs.registration import register, registry

ENV_ID = "TrafficGym/Roundabout-v0"

if ENV_ID not in registry:
    register(id=ENV_ID, entry_point="trafficgym.environments.single_agent:RoundaboutEnv")

__all__ = ["ENV_ID"]
