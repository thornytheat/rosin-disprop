"""Independent unit tests for vat_checkpoint SQLite WAL ledger and versioning."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rosin_disprop.vat_checkpoint.contracts import (
    OptimisticLockError,
    QuarantineEntry,
    RetractionEntry,
    RuleVersionError,
    RuleVersionSpec,
)
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


class TestVatCheckpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.store = VatCheckpointService(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_bootstrap_initializes_active_rule_and_genesis_checkpoint(self) -> None:
        rule = self.store.get_active_rule()
        ckpt = self.store.load_checkpoint()
        self.assertEqual(rule.version_id, "rule-v1")
        self.assertTrue(rule.is_active())
        self.assertEqual(ckpt.revision, 0)
        self.assertEqual(ckpt.step_index, 0)
        self.assertEqual(len(ckpt.weights), 6)

    def test_idempotent_commit_and_optimistic_lock_conflict(self) -> None:
        ckpt0 = self.store.load_checkpoint()
        w1 = tuple(w + 0.01 for w in ckpt0.weights)
        ckpt1, entry1 = self.store.commit_step(
            idempotency_key="batch-idem-1",
            expected_revision=0,
            rule_version="rule-v1",
            new_weights=w1,
            active_count=4,
            delta_weight=5.0,
            digest="dig-001",
        )
        self.assertEqual(ckpt1.revision, 1)
        self.assertFalse(entry1.was_duplicate)
        self.assertAlmostEqual(ckpt1.total_active_weight, 5.0)

        # Replay with identical idempotency key does NOT increment revision or weight
        ckpt_dup, entry_dup = self.store.commit_step(
            idempotency_key="batch-idem-1",
            expected_revision=0,
            rule_version="rule-v1",
            new_weights=w1,
            active_count=4,
            delta_weight=5.0,
            digest="dig-001",
        )
        self.assertTrue(entry_dup.was_duplicate)
        self.assertEqual(ckpt_dup.revision, 1)
        self.assertAlmostEqual(ckpt_dup.total_active_weight, 5.0)

        # Distinct key with stale revision 0 raises OptimisticLockError
        with self.assertRaises(OptimisticLockError):
            self.store.commit_step(
                idempotency_key="batch-conflict-2",
                expected_revision=0,
                rule_version="rule-v1",
                new_weights=w1,
                active_count=2,
                delta_weight=2.0,
                digest="dig-002",
            )

    def test_rule_version_register_and_rollback_status_transition(self) -> None:
        v2 = self.store.register_rule(
            RuleVersionSpec(version_id="rule-v2", acid_scale_factor=1.2), activate=True
        )
        self.assertEqual(v2.status, "active")
        self.assertEqual(self.store.get_rule("rule-v1").status, "archived")
        self.assertEqual(self.store.load_checkpoint().rule_version, "rule-v2")

        restored = self.store.rollback_rule("rule-v1")
        self.assertEqual(restored.version_id, "rule-v1")
        self.assertEqual(self.store.get_active_rule().version_id, "rule-v1")
        self.assertEqual(self.store.get_rule("rule-v2").status, "rolled_back")
        with self.assertRaises(RuleVersionError):
            self.store.assert_rule_active("rule-v2")

    def test_quarantine_and_retraction_entries_persist_and_deduct_weight(self) -> None:
        ckpt0 = self.store.load_checkpoint()
        self.store.commit_step(
            idempotency_key="commit-q1",
            expected_revision=ckpt0.revision,
            rule_version="rule-v1",
            new_weights=ckpt0.weights,
            active_count=3,
            delta_weight=4.5,
            digest="dig-q1",
        )
        self.store.record_quarantine(
            QuarantineEntry(
                quarantine_id="qr-01",
                shard_id="shard-Z9",
                vat_code="VAT-Z9",
                rule_version="rule-v1",
                reason="yield_deviation_exceeded",
                grad_norm=1.9,
                downweight_factor=0.0,
                recorded_ts=1_760_000_000,
            )
        )
        applied = self.store.record_retraction(
            RetractionEntry(
                batch_ticket="VT-RET-1",
                rule_version="rule-v1",
                delta_weight=1.5,
                reason="late_lab_correction",
                retracted_ts=1_760_000_050,
            )
        )
        self.assertTrue(applied)
        self.assertEqual(len(self.store.list_quarantines()), 1)
        self.assertEqual(len(self.store.list_retractions()), 1)
        self.assertAlmostEqual(self.store.load_checkpoint().total_active_weight, 3.0)

    def test_wal_file_persistence_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "rosin_wal.db")
            s1 = VatCheckpointService(db_file)
            s1.register_rule(RuleVersionSpec(version_id="rule-v2", acid_scale_factor=1.15))
            ckpt = s1.load_checkpoint()
            s1.commit_step(
                idempotency_key="wal-commit-1",
                expected_revision=ckpt.revision,
                rule_version="rule-v2",
                new_weights=ckpt.weights,
                active_count=5,
                delta_weight=6.25,
                digest="wal-dig-1",
            )
            s1.close()

            s2 = VatCheckpointService(db_file)
            try:
                self.assertEqual(s2.get_active_rule().version_id, "rule-v2")
                reloaded = s2.load_checkpoint()
                self.assertEqual(reloaded.revision, 1)
                self.assertAlmostEqual(reloaded.total_active_weight, 6.25)
                self.assertEqual(len(s2.list_commits()), 1)
            finally:
                s2.close()

    def test_unknown_rule_version_raises_rule_version_error(self) -> None:
        with self.assertRaises(RuleVersionError):
            self.store.get_rule("rule-nonexistent")
        with self.assertRaises(RuleVersionError):
            self.store.rollback_rule("rule-nonexistent")

    def test_unknown_checkpoint_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.store.load_checkpoint("missing-ckpt")


if __name__ == "__main__":
    unittest.main()
