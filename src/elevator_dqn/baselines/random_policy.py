"""Random baseline policy for the toy elevator environment."""

from __future__ import annotations

import numpy as np


class RandomPolicy:
    """Policy that samples uniformly from the environment action space."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        """Create a reproducible random policy.

        Args:
            seed: Optional seed for the policy's own action sampler.
        """

        self.rng = np.random.default_rng(seed)  # Independent RNG for baseline actions.

    def __call__(self, observation: np.ndarray, info: dict, env) -> int:
        """Return one random action for the current environment state."""

        del observation, info
        return int(self.rng.integers(env.action_space.n))
