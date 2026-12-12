"""Outlier shard screening, down-weighting, and exact retraction delta kernels."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from rosin_disprop.agitator_sum.contracts import (
    QUANT_SCALE,
    GradContribution,
    ShardReduction,
)
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec

from .contracts import DeviationPolicy, OutlierShardNotice


def shard_grad_l2_norm(reduction: ShardReduction) -> float:
    """Compute overflow-safe L2 norm of a shard's mean gradient."""
    grad = reduction.mean_gradient
    max_abs = max((abs(g) for g in grad), default=0.0)
    if max_abs == 0.0:
        return 0.0
    return max_abs * math.sqrt(sum((g / max_abs) ** 2 for g in grad))


def downweight_reduction(reduction: ShardReduction, factor: float) -> ShardReduction:
    """Scale quantized shard weight and gradient cleanly by a downweight factor."""
    if factor <= 0.0:
        return ShardReduction(
            shard_id=reduction.shard_id,
            rule_version=reduction.rule_version,
            vat_codes=reduction.vat_codes,
            active_count=0,
            padding_skipped=reduction.padding_skipped + reduction.active_count,
            weight_q=0,
            grad_q=(0, 0, 0, 0, 0, 0),
            abs_err_q=0,
            sq_err_q=0,
            max_abs_err=0.0,
            canonical_digest=reduction.canonical_digest,
        )
    scaled_grad = tuple(round(g * factor) for g in reduction.grad_q)
    return ShardReduction(
        shard_id=reduction.shard_id,
        rule_version=reduction.rule_version,
        vat_codes=reduction.vat_codes,
        active_count=reduction.active_count,
        padding_skipped=reduction.padding_skipped,
        weight_q=round(reduction.weight_q * factor),
        grad_q=(
            scaled_grad[0],
            scaled_grad[1],
            scaled_grad[2],
            scaled_grad[3],
            scaled_grad[4],
            scaled_grad[5],
        ),
        abs_err_q=round(reduction.abs_err_q * factor),
        sq_err_q=round(reduction.sq_err_q * factor),
        max_abs_err=reduction.max_abs_err,
        canonical_digest=reduction.canonical_digest,
    )


def evaluate_shard_gates(
    reductions: Sequence[ShardReduction],
    rule: RuleVersionSpec,
    policy: DeviationPolicy,
) -> tuple[list[ShardReduction], list[OutlierShardNotice], float]:
    """Screen each shard for gradient spikes or yield drift and isolate outliers."""
    accepted: list[ShardReduction] = []
    notices: list[OutlierShardNotice] = []
    max_dev = 0.0

    for red in reductions:
        if red.active_count == 0 or red.weight_q <= 0:
            accepted.append(red)
            continue
        gnorm = shard_grad_l2_norm(red)
        mae = red.weighted_mae
        max_dev = max(max_dev, mae, red.max_abs_err)
        vat_label = red.vat_codes[0] if red.vat_codes else "VAT-UNKNOWN"

        severe_yield = mae > rule.yield_deviation_limit
        severe_grad = gnorm > policy.max_shard_grad_norm
        if severe_yield or severe_grad:
            reason = (
                "yield_deviation_exceeded"
                if severe_yield and not severe_grad
                else "grad_norm_and_yield_spike"
                if severe_yield and severe_grad
                else "shard_grad_norm_exceeded"
            )
            factor = policy.quarantine_downweight if severe_yield else policy.soft_downweight
            qid = hashlib.sha256(
                f"{red.shard_id}:{red.rule_version}:{red.canonical_digest}".encode("utf-8")
            ).hexdigest()[:16]
            notices.append(
                OutlierShardNotice(
                    quarantine_id=f"qr-{qid}",
                    shard_id=red.shard_id,
                    vat_code=vat_label,
                    reason=reason,
                    grad_norm=gnorm,
                    weighted_mae=mae,
                    downweight_factor=factor,
                )
            )
            if factor > 0.0:
                accepted.append(downweight_reduction(red, factor))
        else:
            accepted.append(red)

    return accepted, notices, max_dev


def compute_retraction_delta(
    contribution: GradContribution,
) -> tuple[float, tuple[int, int, int, int, int, int]]:
    """Produce exact subtractive weight and negated quantized gradient for retraction."""
    neg_grad = (
        -contribution.grad_q[0],
        -contribution.grad_q[1],
        -contribution.grad_q[2],
        -contribution.grad_q[3],
        -contribution.grad_q[4],
        -contribution.grad_q[5],
    )
    return contribution.weight_q / QUANT_SCALE, neg_grad
