"""Facade service for micro-batch accumulation, clipping, and checkpoint stepping."""

from __future__ import annotations

from typing import Sequence

from rosin_disprop.agitator_sum.contracts import ShardReduction
from rosin_disprop.agitator_sum.service import AgitatorSumService
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec
from rosin_disprop.vat_checkpoint.service import VatCheckpointService

from .contracts import (
    AccumulationBuffer,
    StepCommitResult,
    StepScheduleConfig,
    VersionMismatchError,
)
from .grad_stepper import apply_weight_step, clip_gradient_global, compute_catalyst_lr


class CatalystStepService:
    """Accumulates micro-batch reductions and commits clipped weight updates."""

    def __init__(
        self,
        reducer: AgitatorSumService,
        checkpoint_store: VatCheckpointService,
        schedule: StepScheduleConfig | None = None,
    ) -> None:
        self._reducer = reducer
        self._store = checkpoint_store
        self._schedule = schedule or StepScheduleConfig()

    def create_buffer(self, rule_version: str) -> AccumulationBuffer:
        self._store.assert_rule_active(rule_version)
        return AccumulationBuffer(rule_version=rule_version)

    def push_reduction(self, buffer: AccumulationBuffer, reduction: ShardReduction) -> None:
        self._store.assert_rule_active(buffer.rule_version)
        buffer.push(reduction)

    def preview_step(
        self,
        weights: Sequence[float],
        reductions: Sequence[ShardReduction],
        *,
        step_index: int,
        rule: RuleVersionSpec,
    ) -> StepCommitResult:
        """Compute deterministic weight update without persisting to the ledger."""
        for red in reductions:
            if red.rule_version != rule.version_id:
                raise VersionMismatchError(
                    f"Reduction rule {red.rule_version} does not match target {rule.version_id}"
                )
        digest_obj = self._reducer.merge_reductions(reductions)
        lr = compute_catalyst_lr(step_index, self._schedule)
        max_norm = min(self._schedule.max_grad_norm, rule.max_grad_norm)
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_global(
            digest_obj.mean_gradient, max_norm
        )
        new_weights = (
            apply_weight_step(weights, clipped, lr)
            if digest_obj.total_active_weight > 0.0
            else tuple(float(w) for w in weights)
        )
        return StepCommitResult(
            rule_version=rule.version_id,
            step_index=step_index + (1 if digest_obj.total_active_weight > 0.0 else 0),
            checkpoint_revision=-1,
            learning_rate=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            mean_gradient=digest_obj.mean_gradient,
            clipped_gradient=clipped,
            updated_weights=new_weights,
            active_count=digest_obj.active_count,
            total_active_weight=digest_obj.total_active_weight,
            canonical_digest=digest_obj.canonical_digest,
            was_duplicate=False,
        )

    def finalize_and_commit(
        self,
        buffer: AccumulationBuffer,
        *,
        idempotency_key: str,
        checkpoint_id: str = "primary",
    ) -> StepCommitResult:
        """Merge accumulated micro-batches, clip globally, and commit with optimistic lock."""
        active_rule = self._store.assert_rule_active(buffer.rule_version)
        ckpt = self._store.load_checkpoint(checkpoint_id)
        if ckpt.rule_version != active_rule.version_id:
            raise VersionMismatchError(
                f"Checkpoint rule {ckpt.rule_version} diverged from active {active_rule.version_id}"
            )
        preview = self.preview_step(
            ckpt.weights,
            buffer.partials,
            step_index=ckpt.step_index,
            rule=active_rule,
        )
        updated_ckpt, ledger = self._store.commit_step(
            idempotency_key=idempotency_key,
            expected_revision=ckpt.revision,
            rule_version=active_rule.version_id,
            new_weights=preview.updated_weights,
            active_count=preview.active_count,
            delta_weight=preview.total_active_weight,
            digest=preview.canonical_digest,
            checkpoint_id=checkpoint_id,
        )
        buffer.clear()
        return StepCommitResult(
            rule_version=updated_ckpt.rule_version,
            step_index=updated_ckpt.step_index,
            checkpoint_revision=updated_ckpt.revision,
            learning_rate=preview.learning_rate,
            raw_grad_norm=preview.raw_grad_norm,
            clipped_grad_norm=preview.clipped_grad_norm,
            was_clipped=preview.was_clipped,
            mean_gradient=preview.mean_gradient,
            clipped_gradient=preview.clipped_gradient,
            updated_weights=updated_ckpt.weights,
            active_count=ledger.active_count,
            total_active_weight=ledger.active_weight,
            canonical_digest=ledger.digest,
            was_duplicate=ledger.was_duplicate,
        )
