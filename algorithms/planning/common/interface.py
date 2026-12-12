"""Planning boundary: map-frame metres/radians, speed m/s, relative time seconds.

The serialization schema is shared; implementations own conversion in their
adapter module. reset() clears history when an episode or replay generation changes.
"""
from abc import ABC, abstractmethod


class Planner(ABC):
    @abstractmethod
    def reset(self, observation):
        """Clear all cached state for the supplied observation."""

    @abstractmethod
    def plan(self, observation):
        """Return a trajectory (x, y, yaw, speed, time) and diagnostics."""
