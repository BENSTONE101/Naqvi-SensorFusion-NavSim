"""Sensor noise, dropout, invalid spike, and bias-drift models."""

from __future__ import annotations

import math

import numpy as np


def apply_range_noise_and_faults(
    true_ranges: np.ndarray,
    hit_mask: np.ndarray,
    *,
    min_range_m: float,
    max_range_m: float,
    noise_std: np.ndarray,
    dropout_prob: float,
    invalid_prob: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply Gaussian noise, random dropout, and invalid outlier spikes to raycast ranges.

    Returns:
        measured: noisy range array (NaN where dropped or out of range)
        valid: bool mask of valid usable measurements
        dropped: bool mask of dropped beams
        invalid_spike: bool mask of injected invalid readings
    """
    n = true_ranges.shape[0]
    measured = np.full(n, np.nan, dtype=np.float64)
    dropped = rng.random(n) < dropout_prob
    invalid_spike = (~dropped) & (rng.random(n) < invalid_prob)

    in_bounds = hit_mask & (true_ranges >= min_range_m) & (true_ranges <= max_range_m)
    good = in_bounds & (~dropped) & (~invalid_spike)

    if np.any(good):
        noisy = true_ranges[good] + rng.normal(0.0, noise_std[good])
        noisy = np.clip(noisy, min_range_m, max_range_m)
        measured[good] = noisy

    # Inject random false/invalid spikes (either near-zero glitches or random mid-range noise)
    if np.any(invalid_spike):
        spikes = rng.uniform(min_range_m, max_range_m, size=int(np.sum(invalid_spike)))
        measured[invalid_spike] = spikes

    # A free-space beam (no hit within max_range, not dropped, not invalid) is still valid free space
    free_valid = (~hit_mask) & (~dropped) & (~invalid_spike)
    valid = good | free_valid | invalid_spike
    return measured, valid, dropped, invalid_spike


def step_random_walk_bias(
    current_bias: float, drift_coeff: float, dt: float, rng: np.random.Generator
) -> float:
    """Advance sensor bias via discrete Brownian random walk."""
    if drift_coeff <= 0.0 or dt <= 0.0:
        return current_bias
    return current_bias + float(rng.normal(0.0, drift_coeff * math.sqrt(dt)))
