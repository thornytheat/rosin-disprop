"""Public contracts for micro-batch gradient accumulation and stepping."""

from __future__ import annotations

from dataclasses import dataclass, field

from rosin_disprop.agitator_sum.contracts import ShardReduction


class VersionMismatchError(ValueError):
    """Raised when a stale rule-version reduction is pushed into an active buffer."""


@dataclass(frozen=True)
class StepScheduleConfig:
    """Catalyst activity decay learning-rate schedule and clipping parameters."""

    base_lr: float = 0.08
    decay_rate: float = 0.05
    min_lr: float = 0.005
    max_grad_norm: float = 2.0

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr <= 0.0:
            raise ValueError("Learning rates must be positive")
        if self.decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")


@dataclass
class AccumulationBuffer:
    """Mutable version-pinned accumulator holding micro-batch partial reductions."""

    rule_version: str
    partials: list[ShardReduction] = field(default_factory=list)

    def push(self, reduction: ShardReduction) -> None:
        if reduction.rule_version != self.rule_version:
            raise VersionMismatchError(
                f"Buffer bound to {self.rule_version}; rejected reduction from {reduction.rule_version}"
            )
        self.partials.append(reduction)

    @property
    def micro_batch_count(self) -> int:
        return len(self.partials)

    @property
    def total_active_count(self) -> int:
        return sum(p.active_count for p in self.partials)

    def clear(self) -> None:
        self.partials.clear()


@dataclass(frozen=True)
class StepCommitResult:
    """Outcome of finalizing an accumulated batch and advancing the checkpoint."""

    rule_version: str
    step_index: int
    checkpoint_revision: int
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_gradient: tuple[float, ...]
    clipped_gradient: tuple[float, ...]
    updated_weights: tuple[float, ...]
    active_count: int
    total_active_weight: float
    canonical_digest: str
    was_duplicate: bool
