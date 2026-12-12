"""Independent unit tests for acid_arbiter drift gating, quarantine, and retraction."""

from __future__ import annotations

import unittest

from rosin_disprop.acid_arbiter.contracts import DeviationPolicy
from rosin_disprop.acid_arbiter.service import AcidArbiterService
from rosin_disprop.agitator_sum.service import AgitatorSumService
from rosin_disprop.catalyst_step.service import CatalystStepService
from rosin_disprop.kettle_feed.contracts import VatChargeRecord
from rosin_disprop.kettle_feed.service import KettleFeedService
from rosin_disprop.resin_scale.service import ResinScaleService
from rosin_disprop.vat_checkpoint.contracts import RuleVersionError, RuleVersionSpec
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


def _record(ticket: str, vat: str, dehydro: float, weight: float = 1.0) -> VatChargeRecord:
    return VatChargeRecord(
        batch_ticket=ticket,
        vat_code=vat,
        assay_ts=1_760_000_100,
        acid_number=166.0,
        softening_c=77.5,
        pd_carbon_pct=0.07,
        abietic_ratio=0.35,
        stirrer_rpm=160.0,
        dehydro_yield=dehydro,
        sample_weight=weight,
    )


class TestAcidArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.store = VatCheckpointService(":memory:")
        self.feed = KettleFeedService()
        self.scaler = ResinScaleService()
        self.reducer = AgitatorSumService()
        self.stepper = CatalystStepService(self.reducer, self.store)
        self.arbiter = AcidArbiterService(
            self.stepper,
            self.store,
            policy=DeviationPolicy(max_shard_grad_norm=0.8, quarantine_downweight=0.0),
        )

    def tearDown(self) -> None:
        self.store.close()

    def _reduce_shard(self, records: list[VatChargeRecord], shard_id: str, rule: RuleVersionSpec):
        mbs, _ = self.feed.frame_batches(records, micro_batch_size=len(records), shard_id=shard_id)
        scaled = self.scaler.scale_micro_batch(mbs[0], rule=rule)
        return self.reducer.reduce_scaled_batch(scaled, self.store.load_checkpoint().weights), scaled

    def test_late_retraction_and_outlier_quarantine_isolation(self) -> None:
        rule = self.store.get_active_rule()
        clean_recs = [_record("VT-CLN-1", "VAT-A1", 0.54, 1.5), _record("VT-CLN-2", "VAT-A1", 0.56, 1.2)]
        outlier_recs = [_record("VT-BAD-1", "VAT-Z9", 0.05, 2.0)]

        red_clean, scaled_clean = self._reduce_shard(clean_recs, "shard-A1", rule)
        red_outlier, _ = self._reduce_shard(outlier_recs, "shard-Z9", rule)

        verdict = self.arbiter.arbitrate_and_commit(
            [red_clean, red_outlier], idempotency_key="arb-001"
        )
        self.assertEqual(len(verdict.quarantined_notices), 1)
        self.assertEqual(verdict.quarantined_notices[0].vat_code, "VAT-Z9")
        self.assertIsNotNone(verdict.step_result)
        assert verdict.step_result is not None
        self.assertEqual(verdict.step_result.active_count, 2)
        self.assertAlmostEqual(verdict.step_result.total_active_weight, 2.7, places=6)
        self.assertEqual(len(self.store.list_quarantines()), 1)

        # Late retraction for VT-CLN-1 subtracts exactly 1.5 without touching other tickets
        contrib = self.reducer.compute_single_contribution(
            scaled_clean.vectors[0], self.store.load_checkpoint().weights
        )
        assert contrib is not None
        receipt = self.arbiter.retract_late_assay(contrib, reason="retest_humidity_error")
        self.assertTrue(receipt.applied)
        self.assertAlmostEqual(receipt.deducted_weight, 1.5, places=6)
        self.assertAlmostEqual(self.store.load_checkpoint().total_active_weight, 1.2, places=6)

        # Duplicate retraction is idempotent
        dup = self.arbiter.retract_late_assay(contrib)
        self.assertFalse(dup.applied)
        self.assertAlmostEqual(self.store.load_checkpoint().total_active_weight, 1.2, places=6)

    def test_rolled_back_rule_version_rejects_stale_batch(self) -> None:
        v2 = self.store.register_rule(RuleVersionSpec(version_id="rule-v2", acid_scale_factor=1.3))
        red_v2, _ = self._reduce_shard([_record("VT-V2-1", "VAT-A1", 0.55)], "shard-v2", v2)
        self.store.rollback_rule("rule-v1")

        rev_before = self.store.load_checkpoint().revision
        with self.assertRaises(RuleVersionError):
            self.arbiter.arbitrate_and_commit([red_v2], idempotency_key="stale-v2-commit")
        self.assertEqual(self.store.load_checkpoint().revision, rev_before)

    def test_all_outlier_batch_quarantines_without_advancing_checkpoint(self) -> None:
        rule = self.store.get_active_rule()
        red_bad, _ = self._reduce_shard([_record("VT-OUT-1", "VAT-Z9", 0.02)], "shard-Z9", rule)
        verdict = self.arbiter.arbitrate_and_commit([red_bad], idempotency_key="all-bad-001")
        self.assertIsNone(verdict.step_result)
        self.assertEqual(len(verdict.quarantined_notices), 1)
        self.assertEqual(self.store.load_checkpoint().revision, 0)

    def test_mixed_rule_versions_in_single_submission_rejected(self) -> None:
        v1 = self.store.get_active_rule()
        v2 = RuleVersionSpec(version_id="rule-v2")
        red1, _ = self._reduce_shard([_record("VT-1", "VAT-A1", 0.55)], "shard-1", v1)
        red2, _ = self._reduce_shard([_record("VT-2", "VAT-A2", 0.55)], "shard-2", v2)
        with self.assertRaises(RuleVersionError):
            self.arbiter.arbitrate_and_commit([red1, red2], idempotency_key="mix-001")

    def test_empty_reduction_list_returns_noop_verdict(self) -> None:
        verdict = self.arbiter.arbitrate_and_commit([], idempotency_key="empty-001")
        self.assertIsNone(verdict.step_result)
        self.assertEqual(verdict.max_yield_deviation, 0.0)
        self.assertEqual(verdict.rule_version, "rule-v1")

    def test_soft_downweight_on_grad_norm_spike_preserves_scaled_shard(self) -> None:
        soft_arbiter = AcidArbiterService(
            self.stepper,
            self.store,
            policy=DeviationPolicy(max_shard_grad_norm=0.05, soft_downweight=0.25),
        )
        rule = self.store.get_active_rule()
        # High acid_number creates larger gradient norm while MAE remains within 0.18
        rec = VatChargeRecord(
            batch_ticket="VT-SPIKE",
            vat_code="VAT-B2",
            assay_ts=1_760_000_200,
            acid_number=184.0,
            softening_c=88.0,
            pd_carbon_pct=0.14,
            abietic_ratio=0.55,
            stirrer_rpm=235.0,
            dehydro_yield=0.84,
            sample_weight=2.0,
        )
        red, _ = self._reduce_shard([rec], "shard-B2", rule)
        verdict = soft_arbiter.arbitrate_and_commit([red], idempotency_key="soft-001")
        self.assertEqual(len(verdict.quarantined_notices), 1)
        self.assertEqual(verdict.quarantined_notices[0].downweight_factor, 0.25)
        self.assertIsNotNone(verdict.step_result)
        assert verdict.step_result is not None
        self.assertAlmostEqual(verdict.step_result.total_active_weight, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
