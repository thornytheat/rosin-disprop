"""Independent unit tests for agitator_sum deterministic tree reduction."""

from __future__ import annotations

import random
import unittest

from rosin_disprop.agitator_sum.service import AgitatorSumService
from rosin_disprop.kettle_feed.contracts import VatChargeRecord
from rosin_disprop.kettle_feed.service import KettleFeedService
from rosin_disprop.resin_scale.service import ResinScaleService
from rosin_disprop.vat_checkpoint.contracts import DEFAULT_WEIGHTS, RuleVersionSpec


def _sample_records(n: int = 19) -> list[VatChargeRecord]:
    rng = random.Random(5501)
    out = []
    for i in range(n):
        out.append(
            VatChargeRecord(
                batch_ticket=f"VT-SUM-{i:04d}",
                vat_code=f"VAT-{(i % 3) + 1}",
                assay_ts=1_760_000_000 + i * 30,
                acid_number=160.0 + rng.uniform(0.0, 12.0),
                softening_c=74.0 + rng.uniform(0.0, 8.0),
                pd_carbon_pct=0.05 + rng.uniform(0.0, 0.05),
                abietic_ratio=0.25 + rng.uniform(0.0, 0.2),
                stirrer_rpm=120.0 + rng.uniform(0.0, 70.0),
                dehydro_yield=0.48 + rng.uniform(0.0, 0.22),
                sample_weight=round(rng.uniform(0.6, 2.4), 3),
            )
        )
    return out


class TestAgitatorSum(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = KettleFeedService()
        self.scaler = ResinScaleService()
        self.reducer = AgitatorSumService()
        self.rule = RuleVersionSpec(version_id="rule-v1")

    def test_five_mode_canonical_equivalence(self) -> None:
        recs = _sample_records(19)
        single_mbs, _ = self.feed.frame_single_items(recs)
        micro_mbs, _ = self.feed.frame_batches(recs, micro_batch_size=4)
        full_mbs, _ = self.feed.frame_batches(recs, micro_batch_size=19)
        shuffled = list(recs)
        random.Random(77).shuffle(shuffled)
        shuf_mbs, _ = self.feed.frame_batches(shuffled, micro_batch_size=5)
        shards = self.feed.shard_batches(
            shuffled, shard_count=4, micro_batch_size=3, pad_to_multiple=True, extra_padding_per_shard=2
        )
        sharded_mbs = tuple(mb for s in shards for mb in s.micro_batches)

        digests = []
        for mbs in (single_mbs, micro_mbs, full_mbs, shuf_mbs, sharded_mbs):
            scaled = self.scaler.scale_many(mbs, rule=self.rule)
            digests.append(self.reducer.reduce_and_merge(scaled, DEFAULT_WEIGHTS))

        ref = digests[0]
        for other in digests[1:]:
            self.assertEqual(other.canonical_digest, ref.canonical_digest)
            self.assertEqual(other.active_count, ref.active_count)
            self.assertEqual(other.total_active_weight, ref.total_active_weight)
            for a, b in zip(ref.mean_gradient, other.mean_gradient):
                self.assertLessEqual(abs(a - b), 1e-12)

    def test_padding_only_microbatch_contributes_zero(self) -> None:
        recs = _sample_records(3)
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=4, extra_padding_slots=5, pad_to_multiple=True)
        scaled = self.scaler.scale_many(mbs, rule=self.rule)
        red_all = self.reducer.reduce_and_merge(scaled, DEFAULT_WEIGHTS)
        raw_mbs, _ = self.feed.frame_batches(recs, micro_batch_size=3, pad_to_multiple=False)
        red_raw = self.reducer.reduce_and_merge(
            self.scaler.scale_many(raw_mbs, rule=self.rule), DEFAULT_WEIGHTS
        )
        self.assertEqual(red_all.canonical_digest, red_raw.canonical_digest)
        self.assertEqual(red_all.active_count, 3)

    def test_mixed_rule_versions_rejected_in_merge(self) -> None:
        recs = _sample_records(4)
        mb1, _ = self.feed.frame_batches(recs[:2], micro_batch_size=2)
        mb2, _ = self.feed.frame_batches(recs[2:], micro_batch_size=2)
        r1 = self.reducer.reduce_scaled_batch(
            self.scaler.scale_micro_batch(mb1[0], RuleVersionSpec("rule-v1")), DEFAULT_WEIGHTS
        )
        r2 = self.reducer.reduce_scaled_batch(
            self.scaler.scale_micro_batch(mb2[0], RuleVersionSpec("rule-v2")), DEFAULT_WEIGHTS
        )
        with self.assertRaises(ValueError):
            self.reducer.merge_reductions([r1, r2])

    def test_empty_reduction_returns_zero_gradient(self) -> None:
        merged = self.reducer.merge_reductions([])
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.mean_gradient, (0.0,) * 6)
        self.assertEqual(merged.weighted_mae, 0.0)

    def test_invalid_weight_dimension_raises(self) -> None:
        recs = _sample_records(1)
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=1)
        scaled = self.scaler.scale_micro_batch(mbs[0], self.rule)
        with self.assertRaises(ValueError):
            self.reducer.reduce_scaled_batch(scaled, (0.1, 0.2))

    def test_single_contribution_matches_batch_of_one(self) -> None:
        recs = _sample_records(1)
        mbs, _ = self.feed.frame_batches(recs, micro_batch_size=1)
        scaled = self.scaler.scale_micro_batch(mbs[0], self.rule)
        contrib = self.reducer.compute_single_contribution(scaled.vectors[0], DEFAULT_WEIGHTS)
        red = self.reducer.reduce_scaled_batch(scaled, DEFAULT_WEIGHTS)
        self.assertIsNotNone(contrib)
        assert contrib is not None
        self.assertEqual(red.grad_q, contrib.grad_q)
        self.assertEqual(red.weight_q, contrib.weight_q)


if __name__ == "__main__":
    unittest.main()
