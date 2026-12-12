"""Deterministic canonical-order tree reduction for cross-shard rosin vat gradients."""

from .contracts import GradContribution, ReducedBatchDigest, ShardReduction
from .service import AgitatorSumService

__all__ = [
    "AgitatorSumService",
    "GradContribution",
    "ReducedBatchDigest",
    "ShardReduction",
]
