"""Facade service for deterministic per-shard and global rosin gradient reduction."""

from __future__ import annotations

from typing import Iterable, Sequence

from rosin_disprop.resin_scale.contracts import ScaleBatchReport, ScaledVatVector

from .contracts import GradContribution, ReducedBatchDigest, ShardReduction
from .tree_reducer import (
    compute_ticket_gradient,
    merge_shard_reductions,
    reduce_contributions,
)


class AgitatorSumService:
    """Computes and deterministically reduces gradients across micro-batches and shards."""

    def reduce_vectors(
        self,
        vectors: Iterable[ScaledVatVector],
        weights: Sequence[float],
        *,
        shard_id: str,
        rule_version: str,
    ) -> ShardReduction:
        contribs: list[GradContribution] = []
        pad_skipped = 0
        for vec in vectors:
            item = compute_ticket_gradient(vec, weights)
            if item is None:
                pad_skipped += 1
            else:
                contribs.append(item)
        return reduce_contributions(
            contribs,
            shard_id=shard_id,
            rule_version=rule_version,
            padding_skipped=pad_skipped,
        )

    def reduce_scaled_batch(
        self,
        report: ScaleBatchReport,
        weights: Sequence[float],
    ) -> ShardReduction:
        return self.reduce_vectors(
            report.vectors,
            weights,
            shard_id=report.micro_batch_id,
            rule_version=report.rule_version,
        )

    def reduce_and_merge(
        self,
        reports: Sequence[ScaleBatchReport],
        weights: Sequence[float],
        *,
        merged_shard_id: str = "global",
    ) -> ReducedBatchDigest:
        partials = [self.reduce_scaled_batch(rep, weights) for rep in reports]
        return self.merge_reductions(partials, merged_shard_id=merged_shard_id)

    def merge_reductions(
        self,
        reductions: Sequence[ShardReduction],
        *,
        merged_shard_id: str = "global",
    ) -> ReducedBatchDigest:
        merged = merge_shard_reductions(reductions, merged_shard_id=merged_shard_id)
        return ReducedBatchDigest(
            rule_version=merged.rule_version,
            shard_count=len(reductions),
            active_count=merged.active_count,
            padding_skipped=merged.padding_skipped,
            total_active_weight=merged.total_active_weight,
            mean_gradient=merged.mean_gradient,
            weighted_mae=merged.weighted_mae,
            max_abs_err=merged.max_abs_err,
            canonical_digest=merged.canonical_digest,
            merged_reduction=merged,
        )

    def compute_single_contribution(
        self,
        vec: ScaledVatVector,
        weights: Sequence[float],
    ) -> GradContribution | None:
        return compute_ticket_gradient(vec, weights)
