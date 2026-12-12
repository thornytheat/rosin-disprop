"""Canonical-sorted pairwise tree reduction with exact fixed-point accumulation."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

from rosin_disprop.resin_scale.contracts import ScaledVatVector

from .contracts import GRAD_DIM, QUANT_SCALE, GradContribution, ShardReduction


def quantize_value(value: float) -> int:
    """Convert a finite float to fixed-point integer at 1e-12 resolution."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value encountered during quantization: {value}")
    return round(value * QUANT_SCALE)


def compute_ticket_gradient(vec: ScaledVatVector, weights: Sequence[float]) -> GradContribution | None:
    """Compute weighted squared-loss gradient for one active scaled vat vector."""
    if len(weights) != GRAD_DIM:
        raise ValueError(f"Expected {GRAD_DIM} model weights, got {len(weights)}")
    if vec.is_padding or vec.effective_weight <= 0.0:
        return None
    pred = weights[5] + sum(weights[i] * vec.features[i] * vec.feature_mask[i] for i in range(5))
    err = pred - vec.dehydro_yield
    w = vec.effective_weight
    grad_q = (
        quantize_value(w * err * vec.features[0] * vec.feature_mask[0]),
        quantize_value(w * err * vec.features[1] * vec.feature_mask[1]),
        quantize_value(w * err * vec.features[2] * vec.feature_mask[2]),
        quantize_value(w * err * vec.features[3] * vec.feature_mask[3]),
        quantize_value(w * err * vec.features[4] * vec.feature_mask[4]),
        quantize_value(w * err),
    )
    return GradContribution(
        batch_ticket=vec.batch_ticket,
        vat_code=vec.vat_code,
        rule_version=vec.rule_version,
        weight_q=quantize_value(w),
        grad_q=grad_q,
        abs_err_q=quantize_value(w * abs(err)),
        sq_err_q=quantize_value(w * err * err),
        predicted_yield=pred,
        observed_yield=vec.dehydro_yield,
    )


def pairwise_tree_reduce_vec6(
    items: Sequence[tuple[int, int, int, int, int, int]],
) -> tuple[int, int, int, int, int, int]:
    """Reduce 6D fixed-point gradient vectors using a balanced pairwise binary tree."""
    if not items:
        return (0, 0, 0, 0, 0, 0)
    level = list(items)
    while len(level) > 1:
        nxt: list[tuple[int, int, int, int, int, int]] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                a, b = level[i], level[i + 1]
                nxt.append((a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5]))
            else:
                nxt.append(level[i])
        level = nxt
    return level[0]


def pairwise_tree_sum_int(values: Sequence[int]) -> int:
    """Balanced binary tree sum over exact fixed-point integers."""
    if not values:
        return 0
    level = list(values)
    while len(level) > 1:
        level = [
            level[i] + level[i + 1] if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
    return level[0]


def build_canonical_digest(
    *, rule_version: str, active_count: int, weight_q: int,
    grad_q: tuple[int, int, int, int, int, int], abs_err_q: int,
) -> str:
    """Compute a mode-invariant SHA-256 digest over exact reduced accumulators."""
    payload = f"{rule_version}|{active_count}|{weight_q}|{','.join(map(str, grad_q))}|{abs_err_q}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def reduce_contributions(
    contributions: Iterable[GradContribution], *,
    shard_id: str, rule_version: str, padding_skipped: int = 0,
) -> ShardReduction:
    """Sort contributions canonically by batch_ticket and run pairwise tree reduction."""
    ordered = sorted(contributions, key=lambda c: (c.batch_ticket, c.vat_code))
    for item in ordered:
        if item.rule_version != rule_version:
            raise ValueError(f"Mixed rule versions: expected {rule_version}, got {item.rule_version}")
    grad_q = pairwise_tree_reduce_vec6([c.grad_q for c in ordered])
    weight_q = pairwise_tree_sum_int([c.weight_q for c in ordered])
    abs_err_q = pairwise_tree_sum_int([c.abs_err_q for c in ordered])
    sq_err_q = pairwise_tree_sum_int([c.sq_err_q for c in ordered])
    max_abs = max((abs(c.predicted_yield - c.observed_yield) for c in ordered), default=0.0)
    digest = build_canonical_digest(
        rule_version=rule_version, active_count=len(ordered),
        weight_q=weight_q, grad_q=grad_q, abs_err_q=abs_err_q,
    )
    return ShardReduction(
        shard_id=shard_id, rule_version=rule_version,
        vat_codes=tuple(sorted({c.vat_code for c in ordered})),
        active_count=len(ordered), padding_skipped=padding_skipped,
        weight_q=weight_q, grad_q=grad_q, abs_err_q=abs_err_q,
        sq_err_q=sq_err_q, max_abs_err=max_abs, canonical_digest=digest,
    )


def merge_shard_reductions(
    reductions: Sequence[ShardReduction], *, merged_shard_id: str = "global",
) -> ShardReduction:
    """Associatively merge partial shard or micro-batch reductions with exact sums."""
    if not reductions:
        zero = (0, 0, 0, 0, 0, 0)
        dig = build_canonical_digest(
            rule_version="unknown", active_count=0, weight_q=0, grad_q=zero, abs_err_q=0
        )
        return ShardReduction(merged_shard_id, "unknown", (), 0, 0, 0, zero, 0, 0, 0.0, dig)
    rule_version = reductions[0].rule_version
    for red in reductions[1:]:
        if red.rule_version != rule_version:
            raise ValueError(f"Cannot merge reductions across rule versions: {rule_version} vs {red.rule_version}")
    ordered = sorted(reductions, key=lambda r: r.shard_id)
    grad_q = pairwise_tree_reduce_vec6([r.grad_q for r in ordered])
    weight_q = pairwise_tree_sum_int([r.weight_q for r in ordered])
    abs_err_q = pairwise_tree_sum_int([r.abs_err_q for r in ordered])
    sq_err_q = pairwise_tree_sum_int([r.sq_err_q for r in ordered])
    active_count = sum(r.active_count for r in ordered)
    padding_skipped = sum(r.padding_skipped for r in ordered)
    max_abs = max((r.max_abs_err for r in ordered), default=0.0)
    digest = build_canonical_digest(
        rule_version=rule_version, active_count=active_count,
        weight_q=weight_q, grad_q=grad_q, abs_err_q=abs_err_q,
    )
    return ShardReduction(
        shard_id=merged_shard_id, rule_version=rule_version,
        vat_codes=tuple(sorted({v for r in ordered for v in r.vat_codes})),
        active_count=active_count, padding_skipped=padding_skipped,
        weight_q=weight_q, grad_q=grad_q, abs_err_q=abs_err_q,
        sq_err_q=sq_err_q, max_abs_err=max_abs, canonical_digest=digest,
    )
