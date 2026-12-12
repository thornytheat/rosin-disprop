"""Public contracts for per-record gradients and deterministic shard reductions."""

from __future__ import annotations

from dataclasses import dataclass

GRAD_DIM: int = 6
QUANT_SCALE: int = 10**12


@dataclass(frozen=True)
class GradContribution:
    """Weighted per-ticket gradient contribution before tree reduction."""

    batch_ticket: str
    vat_code: str
    rule_version: str
    weight_q: int
    grad_q: tuple[int, int, int, int, int, int]
    abs_err_q: int
    sq_err_q: int
    predicted_yield: float
    observed_yield: float

    @property
    def sample_weight(self) -> float:
        return self.weight_q / QUANT_SCALE


@dataclass(frozen=True)
class ShardReduction:
    """Associative, order-invariant exact reduction for one shard or micro-batch."""

    shard_id: str
    rule_version: str
    vat_codes: tuple[str, ...]
    active_count: int
    padding_skipped: int
    weight_q: int
    grad_q: tuple[int, int, int, int, int, int]
    abs_err_q: int
    sq_err_q: int
    max_abs_err: float
    canonical_digest: str

    @property
    def total_active_weight(self) -> float:
        return self.weight_q / QUANT_SCALE

    @property
    def mean_gradient(self) -> tuple[float, ...]:
        if self.weight_q <= 0:
            return (0.0,) * GRAD_DIM
        return tuple(g / self.weight_q for g in self.grad_q)

    @property
    def weighted_mae(self) -> float:
        if self.weight_q <= 0:
            return 0.0
        return self.abs_err_q / self.weight_q

    @property
    def weighted_mse(self) -> float:
        if self.weight_q <= 0:
            return 0.0
        return self.sq_err_q / self.weight_q


@dataclass(frozen=True)
class ReducedBatchDigest:
    """Merged batch-level reduction summary across all shards and micro-batches."""

    rule_version: str
    shard_count: int
    active_count: int
    padding_skipped: int
    total_active_weight: float
    mean_gradient: tuple[float, ...]
    weighted_mae: float
    max_abs_err: float
    canonical_digest: str
    merged_reduction: ShardReduction
