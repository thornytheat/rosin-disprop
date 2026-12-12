"""SQLite WAL storage engine for vat checkpoints, rules, and audit ledgers."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .contracts import (
    DEFAULT_WEIGHTS,
    BatchLedgerEntry,
    OptimisticLockError,
    QuarantineEntry,
    RetractionEntry,
    RuleVersionError,
    RuleVersionSpec,
    VatCheckpointRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "version_id TEXT PRIMARY KEY, status TEXT NOT NULL, acid_scale_factor REAL NOT NULL,"
    "catalyst_floor REAL NOT NULL, max_grad_norm REAL NOT NULL,"
    "yield_deviation_limit REAL NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS vat_checkpoints ("
    "checkpoint_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, rule_version TEXT NOT NULL,"
    "step_index INTEGER NOT NULL, weights_json TEXT NOT NULL,"
    "total_active_weight REAL NOT NULL, cumulative_digest TEXT NOT NULL, updated_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_commits ("
    "idempotency_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL,"
    "active_count INTEGER NOT NULL, active_weight REAL NOT NULL, digest TEXT NOT NULL, committed_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_shards ("
    "quarantine_id TEXT PRIMARY KEY, shard_id TEXT NOT NULL, vat_code TEXT NOT NULL,"
    "rule_version TEXT NOT NULL, reason TEXT NOT NULL, grad_norm REAL NOT NULL,"
    "downweight_factor REAL NOT NULL, recorded_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retracted_tickets ("
    "batch_ticket TEXT PRIMARY KEY, rule_version TEXT NOT NULL, delta_weight REAL NOT NULL,"
    "reason TEXT NOT NULL, retracted_ts INTEGER NOT NULL);"
)


class SqliteVatLedger:
    """Low-level WAL-backed SQLite ledger with optimistic checkpoint locks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA_SQL)
        self._bootstrap_defaults()

    def _bootstrap_defaults(self) -> None:
        now = int(time.time())
        with self._conn:
            if self._conn.execute("SELECT COUNT(*) FROM rule_versions").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO rule_versions VALUES ('rule-v1','active',1.0,1e-5,2.0,0.18,?)",
                    (now,),
                )
            if self._conn.execute("SELECT COUNT(*) FROM vat_checkpoints WHERE checkpoint_id='primary'").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO vat_checkpoints VALUES ('primary',0,'rule-v1',0,?,0.0,'genesis',?)",
                    (json.dumps(list(DEFAULT_WEIGHTS)), now),
                )

    def close(self) -> None:
        self._conn.close()

    def register_rule(self, spec: RuleVersionSpec, activate: bool = True) -> RuleVersionSpec:
        now = spec.created_ts or int(time.time())
        status = "active" if activate else spec.status
        with self._conn:
            if activate:
                self._conn.execute("UPDATE rule_versions SET status='archived' WHERE status='active'")
            self._conn.execute(
                "INSERT OR REPLACE INTO rule_versions VALUES (?,?,?,?,?,?,?)",
                (spec.version_id, status, spec.acid_scale_factor, spec.catalyst_floor,
                 spec.max_grad_norm, spec.yield_deviation_limit, now),
            )
            if activate:
                self._conn.execute(
                    "UPDATE vat_checkpoints SET rule_version=?, updated_ts=? WHERE checkpoint_id='primary'",
                    (spec.version_id, now),
                )
        return self.get_rule(spec.version_id)

    def rollback_rule(self, target_version: str) -> RuleVersionSpec:
        self.get_rule(target_version)
        now = int(time.time())
        with self._conn:
            self._conn.execute(
                "UPDATE rule_versions SET status='rolled_back' WHERE status='active' AND version_id!=?",
                (target_version,),
            )
            self._conn.execute("UPDATE rule_versions SET status='active' WHERE version_id=?", (target_version,))
            self._conn.execute(
                "UPDATE vat_checkpoints SET rule_version=?, updated_ts=? WHERE checkpoint_id='primary'",
                (target_version, now),
            )
        return self.get_rule(target_version)

    def get_rule(self, version_id: str) -> RuleVersionSpec:
        row = self._conn.execute("SELECT * FROM rule_versions WHERE version_id=?", (version_id,)).fetchone()
        if row is None:
            raise RuleVersionError(f"Unknown rule version: {version_id}")
        return RuleVersionSpec(**dict(row))

    def get_active_rule(self) -> RuleVersionSpec:
        row = self._conn.execute(
            "SELECT * FROM rule_versions WHERE status='active' ORDER BY created_ts DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise RuleVersionError("No active rule version available")
        return RuleVersionSpec(**dict(row))

    def load_checkpoint(self, checkpoint_id: str = "primary") -> VatCheckpointRecord:
        row = self._conn.execute("SELECT * FROM vat_checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        return VatCheckpointRecord(
            checkpoint_id=row["checkpoint_id"],
            revision=row["revision"],
            rule_version=row["rule_version"],
            step_index=row["step_index"],
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            total_active_weight=float(row["total_active_weight"]),
            cumulative_digest=row["cumulative_digest"],
            updated_ts=row["updated_ts"],
        )

    def find_commit(self, idempotency_key: str) -> BatchLedgerEntry | None:
        row = self._conn.execute(
            "SELECT * FROM batch_commits WHERE idempotency_key=?", (idempotency_key,)
        ).fetchone()
        return BatchLedgerEntry(**dict(row), was_duplicate=True) if row is not None else None

    def commit_step(
        self, *, idempotency_key: str, checkpoint_id: str, expected_revision: int,
        rule_version: str, new_weights: tuple[float, ...], active_count: int,
        delta_weight: float, digest: str,
    ) -> tuple[VatCheckpointRecord, BatchLedgerEntry]:
        existing = self.find_commit(idempotency_key)
        if existing is not None:
            return self.load_checkpoint(checkpoint_id), existing
        now = int(time.time())
        with self._conn:
            cur = self._conn.execute(
                "UPDATE vat_checkpoints SET revision=revision+1, rule_version=?, step_index=step_index+1,"
                " weights_json=?, total_active_weight=total_active_weight+?, cumulative_digest=?, updated_ts=?"
                " WHERE checkpoint_id=? AND revision=?",
                (rule_version, json.dumps(list(new_weights)), delta_weight, digest, now, checkpoint_id, expected_revision),
            )
            if cur.rowcount != 1:
                raise OptimisticLockError(f"Stale revision {expected_revision} for checkpoint {checkpoint_id}")
            new_rev = expected_revision + 1
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?,?,?,?,?,?,?)",
                (idempotency_key, rule_version, new_rev, active_count, delta_weight, digest, now),
            )
        entry = BatchLedgerEntry(
            idempotency_key, rule_version, new_rev, active_count, delta_weight, digest, now, False
        )
        return self.load_checkpoint(checkpoint_id), entry

    def record_quarantine(self, entry: QuarantineEntry) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO quarantined_shards VALUES (?,?,?,?,?,?,?,?)",
                (entry.quarantine_id, entry.shard_id, entry.vat_code, entry.rule_version,
                 entry.reason, entry.grad_norm, entry.downweight_factor, entry.recorded_ts),
            )

    def record_retraction(self, entry: RetractionEntry, checkpoint_id: str = "primary") -> bool:
        if self._conn.execute("SELECT 1 FROM retracted_tickets WHERE batch_ticket=?", (entry.batch_ticket,)).fetchone():
            return False
        now = entry.retracted_ts or int(time.time())
        with self._conn:
            self._conn.execute(
                "INSERT INTO retracted_tickets VALUES (?,?,?,?,?)",
                (entry.batch_ticket, entry.rule_version, entry.delta_weight, entry.reason, now),
            )
            self._conn.execute(
                "UPDATE vat_checkpoints SET total_active_weight=MAX(0.0, total_active_weight-?), updated_ts=?"
                " WHERE checkpoint_id=?",
                (entry.delta_weight, now, checkpoint_id),
            )
        return True

    def list_commits(self) -> list[BatchLedgerEntry]:
        rows = self._conn.execute("SELECT * FROM batch_commits ORDER BY committed_ts ASC").fetchall()
        return [BatchLedgerEntry(**dict(r), was_duplicate=False) for r in rows]

    def list_quarantines(self) -> list[QuarantineEntry]:
        rows = self._conn.execute("SELECT * FROM quarantined_shards ORDER BY recorded_ts ASC").fetchall()
        return [QuarantineEntry(**dict(r)) for r in rows]

    def list_retractions(self) -> list[RetractionEntry]:
        rows = self._conn.execute("SELECT * FROM retracted_tickets ORDER BY retracted_ts ASC").fetchall()
        return [RetractionEntry(**dict(r)) for r in rows]
