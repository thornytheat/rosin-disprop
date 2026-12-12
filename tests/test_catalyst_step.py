"""Independent unit tests for catalyst_step accumulation, clipping, and LR decay."""

from __future__ import annotations

import math
import unittest

from rosin_disprop.agitator_sum.service import AgitatorSumService
from rosin_disprop.catalyst_step.contracts import StepScheduleConfig, VersionMismatchError
from rosin_disprop.catalyst_step.service import CatalystStepService
from rosin_disprop.kettle_feed.contracts import VatChargeRecord
from rosin_disprop.kettle_feed.service import KettleFeedService
from rosin_disprop.resin_scale.service import ResinScaleService
from rosin_disprop.vat_checkpoint.contracts import RuleVersionError, RuleVersionSpec
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


def _build_records(n: int = 11, target_yield: float = 0.62) -> list[VatChargeRecord]:
    return [
        VatChargeRecord(
            batch_ticket=f"VT-STEP-{i:03d}",
            vat_code=f"VAT-{(i % 2) + 1}",
            assay_ts=1_760_000_000 + i * 60,
            acid_number=162.0 + i * 1.1,
            softening_c=75.0 + i * 0.6,
            pd_carbon_pct=0.05 + i * 0.004,
            abietic_ratio=0.28 + i * 0.015,
            stirrer_rpm=130.0 + i * 6.0,
            dehydro_yield=target_yield,
            sample_weight=0.8 + (i % 3) * 0.45,
        )
        for i in range(n)
    ]


class TestCatalystStep(unittest.TestCase):
    def setUp(self) -> None:
        self.store = VatCheckpointService(":memory:")
        self.feed = KettleFeedService()
        self.scaler = ResinScaleService()
        self.reducer = AgitatorSumService()
        self.stepper = CatalystStepService(
            self.reducer,
            self.store,
            schedule=StepScheduleConfig(base_lr=0.1, decay_rate=0.1, min_lr=0.01, max_grad_norm=0.25),
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_uneven_microbatch_accumulation_matches_full_batch(self) -> None:
        recs = _build_records(11, target_yield=0.12)
        rule = self.store.get_active_rule()
        weights = self.store.load_checkpoint().weights

        micro_mbs, _ = self.feed.frame_batches(recs, micro_batch_size=4, pad_to_multiple=True)
        full_mbs, _ = self.feed.frame_batches(recs, micro_batch_size=11)

        micro_reds = [
            self.reducer.reduce_scaled_batch(self.scaler.scale_micro_batch(mb, rule), weights)
            for mb in micro_mbs
        ]
        full_reds = [
            self.reducer.reduce_scaled_batch(self.scaler.scale_micro_batch(mb, rule), weights)
            for mb in full_mbs
        ]

        res_micro = self.stepper.preview_step(weights, micro_reds, step_index=0, rule=rule)
        res_full = self.stepper.preview_step(weights, full_reds, step_index=0, rule=rule)

        self.assertTrue(res_micro.was_clipped)
        self.assertTrue(res_full.was_clipped)
        self.assertAlmostEqual(res_micro.clipped_grad_norm, 0.25, places=9)
        for wm, wf in zip(res_micro.updated_weights, res_full.updated_weights):
            self.assertLessEqual(abs(wm - wf), 1e-12)

    def test_buffer_rejects_mismatched_rule_version(self) -> None:
        recs = _build_records(3)
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=3)
        v2 = RuleVersionSpec(version_id="rule-v2")
        red_v2 = self.reducer.reduce_scaled_batch(
            self.scaler.scale_micro_batch(mbs[0], v2), self.store.load_checkpoint().weights
        )
        buf = self.stepper.create_buffer("rule-v1")
        with self.assertRaises(VersionMismatchError):
            self.stepper.push_reduction(buf, red_v2)

    def test_catalyst_decay_learning_rate_respects_floor(self) -> None:
        recs = _build_records(4)
        rule = self.store.get_active_rule()
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=4)
        weights = self.store.load_checkpoint().weights
        reds = [self.reducer.reduce_scaled_batch(self.scaler.scale_micro_batch(mbs[0], rule), weights)]

        step0 = self.stepper.preview_step(weights, reds, step_index=0, rule=rule)
        step5 = self.stepper.preview_step(weights, reds, step_index=5, rule=rule)
        step99 = self.stepper.preview_step(weights, reds, step_index=99, rule=rule)

        self.assertAlmostEqual(step0.learning_rate, 0.1, places=9)
        self.assertAlmostEqual(step5.learning_rate, 0.1 * math.exp(-0.5), places=9)
        self.assertAlmostEqual(step99.learning_rate, 0.01, places=9)

    def test_finalize_and_commit_advances_checkpoint_and_clears_buffer(self) -> None:
        recs = _build_records(6)
        rule = self.store.get_active_rule()
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=3)
        buf = self.stepper.create_buffer(rule.version_id)
        weights = self.store.load_checkpoint().weights
        for mb in mbs:
            red = self.reducer.reduce_scaled_batch(self.scaler.scale_micro_batch(mb, rule), weights)
            self.stepper.push_reduction(buf, red)
        self.assertEqual(buf.micro_batch_count, 2)

        commit = self.stepper.finalize_and_commit(buf, idempotency_key="step-commit-001")
        self.assertEqual(commit.checkpoint_revision, 1)
        self.assertEqual(commit.step_index, 1)
        self.assertEqual(buf.micro_batch_count, 0)

    def test_commit_fails_if_rule_rolled_back_mid_accumulation(self) -> None:
        self.store.register_rule(RuleVersionSpec(version_id="rule-v2"), activate=True)
        recs = _build_records(2)
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=2)
        v2 = self.store.get_active_rule()
        buf = self.stepper.create_buffer("rule-v2")
        red = self.reducer.reduce_scaled_batch(
            self.scaler.scale_micro_batch(mbs[0], v2), self.store.load_checkpoint().weights
        )
        self.stepper.push_reduction(buf, red)
        self.store.rollback_rule("rule-v1")
        with self.assertRaises(RuleVersionError):
            self.stepper.finalize_and_commit(buf, idempotency_key="stale-v2-step")

    def test_schedule_config_validates_positive_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            StepScheduleConfig(base_lr=0.0)
        with self.assertRaises(ValueError):
            StepScheduleConfig(max_grad_norm=-1.0)


if __name__ == "__main__":
    unittest.main()
