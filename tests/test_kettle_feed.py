"""Independent unit tests for kettle_feed windowing, padding, and sharding."""

from __future__ import annotations

import unittest

from rosin_disprop.kettle_feed.contracts import VatChargeRecord, WindowPolicy
from rosin_disprop.kettle_feed.service import KettleFeedService


def _make_record(ticket: str, vat: str, ts: int, weight: float = 1.2) -> VatChargeRecord:
    return VatChargeRecord(
        batch_ticket=ticket,
        vat_code=vat,
        assay_ts=ts,
        acid_number=165.4,
        softening_c=77.2,
        pd_carbon_pct=0.065,
        abietic_ratio=0.33,
        stirrer_rpm=155.0,
        dehydro_yield=0.56,
        sample_weight=weight,
    )


class TestKettleFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = KettleFeedService()

    def test_strict_half_open_window_boundary(self) -> None:
        policy = WindowPolicy(window_start_ts=1000, window_end_ts=2000)
        records = [
            _make_record("VT-01", "VAT-A1", 999),
            _make_record("VT-02", "VAT-A1", 1000),
            _make_record("VT-03", "VAT-A1", 1999),
            _make_record("VT-04", "VAT-A1", 2000),
        ]
        batches, dropped = self.svc.frame_batches(records, micro_batch_size=4, window=policy)
        kept_tickets = [s.record.batch_ticket for b in batches for s in b.slots]
        self.assertEqual(kept_tickets, ["VT-02", "VT-03"])
        self.assertEqual(dropped, 2)

    def test_padding_to_multiple_marks_zero_mask_weight(self) -> None:
        records = [_make_record(f"VT-{i}", "VAT-A1", 1100 + i) for i in range(5)]
        batches, dropped = self.svc.frame_batches(
            records, micro_batch_size=4, pad_to_multiple=True
        )
        self.assertEqual(dropped, 0)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0].active_count, 4)
        self.assertEqual(batches[1].active_count, 1)
        self.assertEqual(batches[1].padding_count, 3)
        for slot in batches[1].slots[1:]:
            self.assertTrue(slot.is_padding)
            self.assertEqual(slot.mask_weight, 0.0)

    def test_deterministic_sharding_invariant_to_input_order(self) -> None:
        records = [
            _make_record("VT-03", "VAT-B2", 1030),
            _make_record("VT-01", "VAT-A1", 1010),
            _make_record("VT-04", "VAT-A1", 1040),
            _make_record("VT-02", "VAT-B2", 1020),
        ]
        s1 = self.svc.shard_batches(records, shard_count=3, micro_batch_size=2)
        s2 = self.svc.shard_batches(list(reversed(records)), shard_count=3, micro_batch_size=2)
        keys1 = [[slot.canonical_key for mb in p.micro_batches for slot in mb.slots] for p in s1]
        keys2 = [[slot.canonical_key for mb in p.micro_batches for slot in mb.slots] for p in s2]
        self.assertEqual(keys1, keys2)

    def test_group_by_vat_isolates_distinct_vats(self) -> None:
        records = [
            _make_record("VT-1", "VAT-A1", 1001),
            _make_record("VT-2", "VAT-Z9", 1002),
            _make_record("VT-3", "VAT-A1", 1003),
        ]
        shards = self.svc.shard_batches(
            records, micro_batch_size=2, group_by_vat=True, pad_to_multiple=False
        )
        self.assertEqual([s.shard_id for s in shards], ["shard-VAT-A1", "shard-VAT-Z9"])
        self.assertEqual(shards[0].vat_codes, ("VAT-A1",))
        self.assertEqual(shards[1].vat_codes, ("VAT-Z9",))

    def test_single_item_framing_and_invalid_inputs(self) -> None:
        records = [_make_record("VT-1", "VAT-A1", 1000), _make_record("VT-2", "VAT-A2", 1005)]
        singles, _ = self.svc.frame_single_items(records)
        self.assertEqual(len(singles), 2)
        self.assertTrue(all(len(mb.slots) == 1 for mb in singles))
        with self.assertRaises(ValueError):
            WindowPolicy(window_start_ts=2000, window_end_ts=2000)
        with self.assertRaises(ValueError):
            self.svc.frame_batches(records, micro_batch_size=0)

    def test_negative_weight_rejected_during_intake(self) -> None:
        bad = _make_record("VT-BAD", "VAT-A1", 1000, weight=-0.5)
        with self.assertRaises(ValueError):
            self.svc.frame_batches([bad], micro_batch_size=2)


if __name__ == "__main__":
    unittest.main()
