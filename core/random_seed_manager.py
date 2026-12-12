"""Deterministic, isolated random stream management for reproducible trials.

Uses numpy.random.SeedSequence so each subsystem (environment layout, dynamic
obstacles, odometry noise, individual sensors, planner) receives a statistically
independent Generator stream without mutating global RNG state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


def _stable_tag_int(tag: str) -> int:
    """Deterministically hash a subsystem tag into a 32-bit unsigned integer."""
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def derive_trial_seed(base_seed: int, trial_index: int, seed_step: int = 1) -> int:
    """Compute a deterministic trial seed for matched C1-C6 comparisons."""
    if base_seed < 0 or trial_index < 0 or seed_step <= 0:
        raise ValueError("base_seed >= 0, trial_index >= 0, and seed_step > 0 are required")
    return int(base_seed + trial_index * seed_step)


@dataclass
class RandomSeedManager:
    """Creates reproducible, isolated NumPy RNG streams for one simulation instance."""

    master_seed: int
    _generators: dict[str, np.random.Generator] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.master_seed, int) or isinstance(self.master_seed, bool) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {self.master_seed!r}")

    def get_rng(self, stream_name: str) -> np.random.Generator:
        """Return (and cache) the deterministic Generator for ``stream_name``."""
        if not stream_name:
            raise ValueError("stream_name must be a non-empty string")
        if stream_name not in self._generators:
            seq = np.random.SeedSequence([self.master_seed, _stable_tag_int(stream_name)])
            self._generators[stream_name] = np.random.default_rng(seq)
        return self._generators[stream_name]

    def reset(self, new_master_seed: int | None = None) -> None:
        """Clear cached streams and optionally assign a new master seed."""
        if new_master_seed is not None:
            if not isinstance(new_master_seed, int) or isinstance(new_master_seed, bool) or new_master_seed < 0:
                raise ValueError(f"new_master_seed must be a non-negative integer, got {new_master_seed!r}")
            self.master_seed = new_master_seed
        self._generators.clear()

    def fork_for_trial(self, trial_index: int, seed_step: int = 1) -> RandomSeedManager:
        """Create a fresh RandomSeedManager for an indexed experimental trial."""
        return RandomSeedManager(derive_trial_seed(self.master_seed, trial_index, seed_step))
