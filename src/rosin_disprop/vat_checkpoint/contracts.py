"""Public data contracts for vat checkpoint persistence and rule versioning."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_WEIGHTS: tuple[float, ...] = (0.04, 0.02, 0.08, 0.06, 0.01, 0.52)


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint update encounters a stale revision."""


class RuleVersionError(ValueError):
    """Raised when an operation references a missing or inactive rule version."""


@dataclass(frozen=True)
class RuleVersionSpec:
    """Process scaling and arbitration thresholds bound to a rule version."""

    version_id: str
    status: str = "active"
    acid_scale_factor: float = 1.0
    catalyst_floor: float = 1e-5
    max_grad_norm: float = 2.0
    yield_deviation_limit: float = 0.18
    created_ts: int = 0

    def is_active(self) -> bool:
        return self.status == "active"

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id, "status": self.status,
            "acid_scale_factor": self.acid_scale_factor, "catalyst_floor": self.catalyst_floor,
            "max_grad_norm": self.max_grad_norm, "yield_deviation_limit": self.yield_deviation_limit,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class VatCheckpointRecord:
    """Persisted model weight snapshot protected by an optimistic revision."""

    checkpoint_id: str
    revision: int
    rule_version: str
    step_index: int
    weights: tuple[float, ...] = field(default_factory=lambda: DEFAULT_WEIGHTS)
    total_active_weight: float = 0.0
    cumulative_digest: str = ""
    updated_ts: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint_id": self.checkpoint_id, "revision": self.revision,
            "rule_version": self.rule_version, "step_index": self.step_index,
            "weights": list(self.weights), "total_active_weight": self.total_active_weight,
            "cumulative_digest": self.cumulative_digest, "updated_ts": self.updated_ts,
        }


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Idempotent commit receipt for a submitted disproportionation batch."""

    idempotency_key: str
    rule_version: str
    checkpoint_revision: int
    active_count: int
    active_weight: float
    digest: str
    committed_ts: int
    was_duplicate: bool = False


@dataclass(frozen=True)
class QuarantineEntry:
    """Persisted record of an outlier vat shard downweighted or isolated."""

    quarantine_id: str
    shard_id: str
    vat_code: str
    rule_version: str
    reason: str
    grad_norm: float
    downweight_factor: float
    recorded_ts: int


@dataclass(frozen=True)
class RetractionEntry:
    """Persisted deduction record for a late-retracted lab assay ticket."""

    batch_ticket: str
    rule_version: str
    delta_weight: float
    reason: str
    retracted_ts: int
