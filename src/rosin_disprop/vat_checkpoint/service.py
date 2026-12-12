"""Facade service for persistent vat checkpoints, rule versions, and audit logs."""

from __future__ import annotations

from .contracts import (
    BatchLedgerEntry,
    QuarantineEntry,
    RetractionEntry,
    RuleVersionError,
    RuleVersionSpec,
    VatCheckpointRecord,
)
from .sqlite_ledger import SqliteVatLedger


class VatCheckpointService:
    """Coordinates rule lifecycle, optimistic checkpoint commits, and audit trails."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._ledger = SqliteVatLedger(db_path=db_path)

    def close(self) -> None:
        self._ledger.close()

    def register_rule(self, spec: RuleVersionSpec, activate: bool = True) -> RuleVersionSpec:
        return self._ledger.register_rule(spec, activate=activate)

    def rollback_rule(self, target_version: str) -> RuleVersionSpec:
        return self._ledger.rollback_rule(target_version)

    def get_rule(self, version_id: str) -> RuleVersionSpec:
        return self._ledger.get_rule(version_id)

    def get_active_rule(self) -> RuleVersionSpec:
        return self._ledger.get_active_rule()

    def assert_rule_active(self, version_id: str) -> RuleVersionSpec:
        spec = self._ledger.get_rule(version_id)
        if not spec.is_active():
            raise RuleVersionError(
                f"Rule version {version_id} is {spec.status}; active version is {self.get_active_rule().version_id}"
            )
        return spec

    def load_checkpoint(self, checkpoint_id: str = "primary") -> VatCheckpointRecord:
        return self._ledger.load_checkpoint(checkpoint_id)

    def find_commit(self, idempotency_key: str) -> BatchLedgerEntry | None:
        return self._ledger.find_commit(idempotency_key)

    def commit_step(
        self,
        *,
        idempotency_key: str,
        expected_revision: int,
        rule_version: str,
        new_weights: tuple[float, ...],
        active_count: int,
        delta_weight: float,
        digest: str,
        checkpoint_id: str = "primary",
    ) -> tuple[VatCheckpointRecord, BatchLedgerEntry]:
        self.assert_rule_active(rule_version)
        return self._ledger.commit_step(
            idempotency_key=idempotency_key,
            checkpoint_id=checkpoint_id,
            expected_revision=expected_revision,
            rule_version=rule_version,
            new_weights=new_weights,
            active_count=active_count,
            delta_weight=delta_weight,
            digest=digest,
        )

    def record_quarantine(self, entry: QuarantineEntry) -> None:
        self._ledger.record_quarantine(entry)

    def record_retraction(self, entry: RetractionEntry, checkpoint_id: str = "primary") -> bool:
        return self._ledger.record_retraction(entry, checkpoint_id=checkpoint_id)

    def list_commits(self) -> list[BatchLedgerEntry]:
        return self._ledger.list_commits()

    def list_quarantines(self) -> list[QuarantineEntry]:
        return self._ledger.list_quarantines()

    def list_retractions(self) -> list[RetractionEntry]:
        return self._ledger.list_retractions()
