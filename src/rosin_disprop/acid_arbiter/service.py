"""Facade service for yield arbitration, outlier quarantine, and late retractions."""

from __future__ import annotations

import time
from typing import Sequence

from rosin_disprop.agitator_sum.contracts import GradContribution, ShardReduction
from rosin_disprop.catalyst_step.contracts import StepCommitResult
from rosin_disprop.catalyst_step.service import CatalystStepService
from rosin_disprop.vat_checkpoint.contracts import (
    QuarantineEntry,
    RetractionEntry,
    RuleVersionError,
)
from rosin_disprop.vat_checkpoint.service import VatCheckpointService

from .contracts import ArbiterVerdict, DeviationPolicy, RetractionReceipt
from .deviation_gate import compute_retraction_delta, evaluate_shard_gates


class AcidArbiterService:
    """Enforces rule-version safety, isolates outlier shards, and applies retractions."""

    def __init__(
        self,
        stepper: CatalystStepService,
        checkpoint_store: VatCheckpointService,
        policy: DeviationPolicy | None = None,
    ) -> None:
        self._stepper = stepper
        self._store = checkpoint_store
        self._policy = policy or DeviationPolicy()

    def arbitrate_and_commit(
        self,
        reductions: Sequence[ShardReduction],
        *,
        idempotency_key: str,
        checkpoint_id: str = "primary",
    ) -> ArbiterVerdict:
        if not reductions:
            active_rule = self._store.get_active_rule()
            return ArbiterVerdict(
                rule_version=active_rule.version_id,
                accepted_reductions=(),
                quarantined_notices=(),
                max_yield_deviation=0.0,
                step_result=None,
            )

        target_version = reductions[0].rule_version
        for red in reductions:
            if red.rule_version != target_version:
                raise RuleVersionError(
                    f"Batch contains mixed rule versions: {target_version} vs {red.rule_version}"
                )
        active_rule = self._store.assert_rule_active(target_version)

        existing = self._store.find_commit(idempotency_key)
        if existing is not None:
            ckpt = self._store.load_checkpoint(checkpoint_id)
            dup_step = StepCommitResult(
                rule_version=existing.rule_version,
                step_index=ckpt.step_index,
                checkpoint_revision=existing.checkpoint_revision,
                learning_rate=0.0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_gradient=(0.0,) * 6,
                clipped_gradient=(0.0,) * 6,
                updated_weights=ckpt.weights,
                active_count=existing.active_count,
                total_active_weight=existing.active_weight,
                canonical_digest=existing.digest,
                was_duplicate=True,
            )
            return ArbiterVerdict(
                rule_version=active_rule.version_id,
                accepted_reductions=tuple(reductions),
                quarantined_notices=(),
                max_yield_deviation=0.0,
                step_result=dup_step,
            )

        accepted, notices, max_dev = evaluate_shard_gates(
            reductions, rule=active_rule, policy=self._policy
        )
        now = int(time.time())
        for notice in notices:
            self._store.record_quarantine(
                QuarantineEntry(
                    quarantine_id=notice.quarantine_id,
                    shard_id=notice.shard_id,
                    vat_code=notice.vat_code,
                    rule_version=active_rule.version_id,
                    reason=notice.reason,
                    grad_norm=notice.grad_norm,
                    downweight_factor=notice.downweight_factor,
                    recorded_ts=now,
                )
            )

        active_accepted = [r for r in accepted if r.active_count > 0 and r.weight_q > 0]
        if not active_accepted:
            return ArbiterVerdict(
                rule_version=active_rule.version_id,
                accepted_reductions=(),
                quarantined_notices=tuple(notices),
                max_yield_deviation=max_dev,
                step_result=None,
            )

        buffer = self._stepper.create_buffer(active_rule.version_id)
        for red in active_accepted:
            self._stepper.push_reduction(buffer, red)
        step_res = self._stepper.finalize_and_commit(
            buffer,
            idempotency_key=idempotency_key,
            checkpoint_id=checkpoint_id,
        )
        return ArbiterVerdict(
            rule_version=active_rule.version_id,
            accepted_reductions=tuple(active_accepted),
            quarantined_notices=tuple(notices),
            max_yield_deviation=max_dev,
            step_result=step_res,
        )

    def retract_late_assay(
        self,
        contribution: GradContribution,
        *,
        reason: str = "late_lab_assay_correction",
        checkpoint_id: str = "primary",
    ) -> RetractionReceipt:
        deducted_weight, neg_grad = compute_retraction_delta(contribution)
        entry = RetractionEntry(
            batch_ticket=contribution.batch_ticket,
            rule_version=contribution.rule_version,
            delta_weight=deducted_weight,
            reason=reason,
            retracted_ts=int(time.time()),
        )
        applied = self._store.record_retraction(entry, checkpoint_id=checkpoint_id)
        return RetractionReceipt(
            batch_ticket=contribution.batch_ticket,
            rule_version=contribution.rule_version,
            deducted_weight=deducted_weight if applied else 0.0,
            negated_grad_q=neg_grad,
            applied=applied,
            reason=reason,
        )
