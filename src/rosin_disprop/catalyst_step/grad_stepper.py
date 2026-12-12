"""Global gradient clipping, catalyst decay LR scheduling, and parameter updates."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import StepScheduleConfig


def compute_catalyst_lr(step_index: int, config: StepScheduleConfig) -> float:
    """Compute exponentially decayed learning rate representing catalyst activity loss."""
    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    decayed = config.base_lr * math.exp(-config.decay_rate * step_index)
    return max(config.min_lr, decayed)


def compute_l2_norm(vector: Sequence[float]) -> float:
    """Overflow-safe Euclidean norm of a gradient vector."""
    if not vector:
        return 0.0
    max_abs = max(abs(x) for x in vector)
    if max_abs == 0.0:
        return 0.0
    scaled_sq = sum((x / max_abs) ** 2 for x in vector)
    return max_abs * math.sqrt(scaled_sq)


def clip_gradient_global(
    gradient: Sequence[float],
    max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, bool]:
    """Clip finalized batch gradient vector by global L2 norm."""
    if max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm must be positive")
    raw_norm = compute_l2_norm(gradient)
    if raw_norm <= max_grad_norm or raw_norm == 0.0:
        return tuple(float(g) for g in gradient), raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    clipped = tuple(float(g) * scale for g in gradient)
    clipped_norm = compute_l2_norm(clipped)
    return clipped, raw_norm, clipped_norm, True


def apply_weight_step(
    weights: Sequence[float],
    clipped_gradient: Sequence[float],
    learning_rate: float,
) -> tuple[float, ...]:
    """Advance model parameters along the negative clipped gradient."""
    if len(weights) != len(clipped_gradient):
        raise ValueError("Weights and gradient lengths must match")
    return tuple(
        float(w) - learning_rate * float(g)
        for w, g in zip(weights, clipped_gradient)
    )
