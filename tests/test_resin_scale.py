"""Independent unit tests for resin_scale normalization, sentinels, and padding masks."""

from __future__ import annotations

import math
import unittest

from rosin_disprop.kettle_feed.contracts import VatChargeRecord
from rosin_disprop.kettle_feed.service import KettleFeedService
from rosin_disprop.resin_scale.contracts import FeatureNormProfile
from rosin_disprop.resin_scale.service import ResinScaleService
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec


def _charge(
    ticket: str,
    *,
    acid: float = 166.5,
    soft: float = 78.0,
    pd: float = 0.07,
    abietic: float = 0.35,
    rpm: float = 160.0,
    dehydro: float = 0.58,
) -> VatChargeRecord:
    return VatChargeRecord(
        batch_ticket=ticket,
        vat_code="VAT-A1",
        assay_ts=1_760_000_000,
        acid_number=acid,
        softening_c=soft,
        pd_carbon_pct=pd,
        abietic_ratio=abietic,
        stirrer_rpm=rpm,
        dehydro_yield=dehydro,
        sample_weight=1.4,
    )


class TestResinScale(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = KettleFeedService()
        self.scaler = ResinScaleService()
        self.rule = RuleVersionSpec(version_id="rule-v1")

    def test_padding_slots_strict_zero_contribution(self) -> None:
        recs = [_charge("VT-1", acid=163.0), _charge("VT-2", acid=171.0)]
        unpadded, _ = self.feed.frame_batches(recs, micro_batch_size=2, pad_to_multiple=False)
        padded, _ = self.feed.frame_batches(
            recs, micro_batch_size=6, pad_to_multiple=True, extra_padding_slots=4
        )
        p_unpad = self.scaler.fit_profile(unpadded[0].slots, rule=self.rule)
        p_pad = self.scaler.fit_profile(padded[0].slots, rule=self.rule)
        self.assertEqual(p_unpad.means, p_pad.means)
        self.assertEqual(p_unpad.stds, p_pad.stds)

        rep = self.scaler.scale_micro_batch(padded[0], rule=self.rule, profile=p_pad)
        self.assertEqual(rep.active_count, 2)
        self.assertEqual(rep.padding_count, 4)
        for vec in rep.vectors[2:]:
            self.assertEqual(vec.effective_weight, 0.0)
            self.assertEqual(vec.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_fault_sentinel_and_zero_variance_guard(self) -> None:
        recs = [
            _charge("VT-1", acid=-999.0, soft=77.5, rpm=160.0),
            _charge("VT-2", acid=float("nan"), soft=77.5, rpm=160.0),
            _charge("VT-3", acid=168.0, soft=77.5, rpm=160.0),
        ]
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=3)
        profile = self.scaler.fit_profile(mbs[0].slots, rule=self.rule)
        self.assertEqual(profile.stds[1], 0.0)
        report = self.scaler.scale_micro_batch(mbs[0], rule=self.rule, profile=profile)
        self.assertGreaterEqual(report.fault_sensor_hits, 2)
        self.assertIn("softening_c", report.zero_var_clamped_dims)
        for vec in report.vectors:
            self.assertTrue(all(math.isfinite(x) for x in vec.features))
        self.assertEqual(report.vectors[0].feature_mask[0], 0.0)
        self.assertEqual(report.vectors[1].feature_mask[0], 0.0)

    def test_shifted_profile_avoids_high_offset_cancellation(self) -> None:
        recs = [
            _charge("VT-1", acid=168.0001),
            _charge("VT-2", acid=168.0002),
            _charge("VT-3", acid=168.0003),
        ]
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=3)
        profile = self.scaler.fit_profile(mbs[0].slots, rule=self.rule)
        expected_std = math.sqrt(2.0 / 3.0) * 1e-4
        self.assertAlmostEqual(profile.means[0], 168.0002, places=10)
        self.assertAlmostEqual(profile.stds[0], expected_std, places=10)

    def test_log_domain_clamped_catalyst_floor(self) -> None:
        recs = [_charge("VT-ZERO-PD", pd=0.0, abietic=0.0)]
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=1)
        rep = self.scaler.scale_micro_batch(mbs[0], rule=self.rule)
        vec = rep.vectors[0]
        self.assertTrue(all(math.isfinite(x) for x in vec.features))
        self.assertEqual(vec.effective_weight, 1.4)

    def test_rule_version_acid_scale_factor_propagates(self) -> None:
        recs = [_charge("VT-1", acid=171.5)]
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=1)
        r1 = RuleVersionSpec(version_id="rule-v1", acid_scale_factor=1.0)
        r2 = RuleVersionSpec(version_id="rule-v2", acid_scale_factor=1.5)
        v1 = self.scaler.scale_micro_batch(mbs[0], rule=r1).vectors[0]
        v2 = self.scaler.scale_micro_batch(mbs[0], rule=r2).vectors[0]
        self.assertAlmostEqual(v2.features[0], v1.features[0] * 1.5, places=9)
        self.assertEqual(v2.rule_version, "rule-v2")

    def test_corrupted_target_yield_masks_sample_weight_to_zero(self) -> None:
        recs = [_charge("VT-BAD-Y", dehydro=-999.0)]
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=1)
        rep = self.scaler.scale_micro_batch(
            mbs[0], rule=self.rule, profile=FeatureNormProfile.plant_default()
        )
        self.assertEqual(rep.active_count, 0)
        self.assertEqual(rep.vectors[0].effective_weight, 0.0)
        self.assertIn("dehydro_yield", rep.vectors[0].fault_fields)


if __name__ == "__main__":
    unittest.main()
