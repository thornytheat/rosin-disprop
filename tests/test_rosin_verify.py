"""Independent unit tests for rosin_verify end-to-end replay, audit, and O(N) bench."""

from __future__ import annotations

import unittest

from rosin_disprop.kettle_feed.contracts import WindowPolicy
from rosin_disprop.rosin_verify.service import RosinVerifyService, generate_sample_charges
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


class TestRosinVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.store = VatCheckpointService(":memory:")
        self.verifier = RosinVerifyService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_five_mode_equivalence_replay_zero_drift(self) -> None:
        records = generate_sample_charges(25, seed=1702)
        report = self.verifier.replay_five_modes(records, micro_batch_size=4)
        self.assertTrue(report.all_modes_aligned)
        self.assertTrue(report.digest_match)
        self.assertLessEqual(report.max_grad_drift, 1e-12)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_version_rollback_isolates_dirty_batches(self) -> None:
        rb = self.verifier.replay_version_rollback()
        self.assertEqual(rb.active_version_after_rollback, "rule-v1")
        self.assertTrue(rb.stale_batch_rejected)
        self.assertTrue(rb.checkpoint_revision_unchanged)
        self.assertIn("rolled_back", rb.rejection_error)

    def test_end_to_end_submission_handles_fault_outlier_and_reconciles(self) -> None:
        records = generate_sample_charges(16, seed=2202, include_fault_and_outlier=True)
        res = self.verifier.submit_batch(
            records,
            idempotency_key="e2e-batch-001",
            micro_batch_size=4,
            group_by_vat=True,
        )
        self.assertEqual(res.checkpoint_revision, 1)
        self.assertGreaterEqual(res.fault_sensor_hits, 1)
        self.assertEqual(res.quarantined_count, 1)
        self.assertFalse(res.was_duplicate)

        # Idempotent replay returns duplicate flag without advancing checkpoint
        res_dup = self.verifier.submit_batch(
            records,
            idempotency_key="e2e-batch-001",
            micro_batch_size=4,
            group_by_vat=True,
        )
        self.assertTrue(res_dup.was_duplicate)
        self.assertEqual(res_dup.checkpoint_revision, 1)

        rec = self.verifier.reconcile_ledger()
        self.assertTrue(rec.balanced)
        self.assertEqual(rec.commit_count, 1)
        self.assertEqual(rec.quarantine_count, 1)

    def test_window_cutoff_drops_out_of_window_records_in_pipeline(self) -> None:
        base_ts = 1_760_000_000
        records = generate_sample_charges(10, seed=3303, base_ts=base_ts)
        window = WindowPolicy(window_start_ts=base_ts + 120, window_end_ts=base_ts + 420)
        res = self.verifier.submit_batch(
            records,
            idempotency_key="win-batch-001",
            window=window,
            micro_batch_size=3,
        )
        self.assertEqual(res.active_count, 5)
        self.assertEqual(res.dropped_out_of_window, 5)

    def test_linear_scaling_benchmark_no_quadratic_blowup(self) -> None:
        bench = self.verifier.run_benchmark(items=400, batch_size=32)
        self.assertEqual(bench.items, 400)
        self.assertGreater(bench.throughput_items_per_sec, 1000.0)
        self.assertGreater(bench.tracemalloc_peak_kb, 0.0)
        self.assertLess(bench.linear_scaling_ratio, 3.5)

    def test_benchmark_validates_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.verifier.run_benchmark(items=0, batch_size=16)
        with self.assertRaises(ValueError):
            self.verifier.run_benchmark(items=100, batch_size=0)


if __name__ == "__main__":
    unittest.main()
