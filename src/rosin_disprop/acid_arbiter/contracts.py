"""Public contracts for dehydroabietic acid yield arbitration and quarantine."""

from __future__ import annotations

from dataclasses import dataclass

from rosin_disprop.agitator_sum.contracts import ShardReduction
from rosin_disprop.catalyst_step.contracts import StepCommitResult


@dataclass(frozen=True)
class DeviationPolicy:
    """Thresholds controlling outlier vat shard down-weighting and quarantine."""

    max_shard_grad_norm: float = 1.2
    quarantine_downweight: float = 0.0
    soft_downweight: float = 0.25

    def __post_init__(self) -> None:
        if self.max_shard_grad_norm <= 0.0:
            raise ValueError("max_shard_grad_norm must be positive")
        if not (0.0 <= self.quarantine_downweight <= 1.0):
            raise ValueError("quarantine_downweight must be in [0, 1]")


@dataclass(frozen=True)
class OutlierShardNotice:
    """Diagnostic record describing why a vat shard was down-weighted or quarantined."""

    quarantine_id: str
    shard_id: str
    vat_code: str
    reason: str
    grad_norm: float
    weighted_mae: float
    downweight_factor: float


@dataclass(frozen=True)
class RetractionReceipt:
    """Audit receipt returned after subtracting a late-retracted lab assay ticket."""

    batch_ticket: str
    rule_version: str
    deducted_weight: float
    negated_grad_q: tuple[int, int, int, int, int, int]
    applied: bool
    reason: str


@dataclass(frozen=True)
class ArbiterVerdict:
    """Complete arbitration decision across clean and quarantined shards."""

    rule_version: str
    accepted_reductions: tuple[ShardReduction, ...]
    quarantined_notices: tuple[OutlierShardNotice, ...]
    max_yield_deviation: float
    step_result: StepCommitResult | None
