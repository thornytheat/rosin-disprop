"""Public contracts for end-to-end verification, equivalence replay, and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineSubmissionReport:
    """Result of executing the full stirred-vat pipeline for a submitted batch."""

    idempotency_key: str
    rule_version: str
    checkpoint_revision: int
    active_count: int
    dropped_out_of_window: int
    fault_sensor_hits: int
    quarantined_count: int
    max_yield_deviation: float
    canonical_digest: str
    was_duplicate: bool
    updated_weights: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "idempotency_key": self.idempotency_key, "rule_version": self.rule_version,
            "checkpoint_revision": self.checkpoint_revision, "active_count": self.active_count,
            "dropped_out_of_window": self.dropped_out_of_window, "fault_sensor_hits": self.fault_sensor_hits,
            "quarantined_count": self.quarantined_count,
            "max_yield_deviation": round(self.max_yield_deviation, 6),
            "canonical_digest": self.canonical_digest, "was_duplicate": self.was_duplicate,
            "updated_weights": [round(w, 8) for w in self.updated_weights],
        }


@dataclass(frozen=True)
class EquivalenceModeResult:
    """Captured gradient, weights, and digest for one execution topology mode."""

    mode: str
    active_count: int
    total_active_weight: float
    canonical_digest: str
    mean_gradient: tuple[float, ...]
    updated_weights: tuple[float, ...]


@dataclass(frozen=True)
class FiveModeReplayReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and sharded+padded."""

    all_modes_aligned: bool
    max_grad_drift: float
    max_weight_drift: float
    digest_match: bool
    modes: tuple[EquivalenceModeResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_modes_aligned": self.all_modes_aligned, "max_grad_drift": self.max_grad_drift,
            "max_weight_drift": self.max_weight_drift, "digest_match": self.digest_match,
            "modes": [
                {
                    "mode": m.mode, "active_count": m.active_count,
                    "total_active_weight": round(m.total_active_weight, 6),
                    "canonical_digest": m.canonical_digest,
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class VersionRollbackReport:
    """Verification that rolled-back rule batches cannot pollute the restored checkpoint."""

    active_version_after_rollback: str
    stale_batch_rejected: bool
    checkpoint_revision_unchanged: bool
    rejection_error: str


@dataclass(frozen=True)
class ReconcileReport:
    """Audit comparison between checkpoint cumulative weight and net ledger entries."""

    balanced: bool
    checkpoint_weight: float
    ledger_net_weight: float
    weight_diff: float
    commit_count: int
    retraction_count: int
    quarantine_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "balanced": self.balanced, "checkpoint_weight": round(self.checkpoint_weight, 8),
            "ledger_net_weight": round(self.ledger_net_weight, 8), "weight_diff": round(self.weight_diff, 12),
            "commit_count": self.commit_count, "retraction_count": self.retraction_count,
            "quarantine_count": self.quarantine_count,
        }


@dataclass(frozen=True)
class BenchReport:
    """O(N) throughput, P95 latency, and tracemalloc memory scaling summary."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    tracemalloc_peak_kb: float
    linear_scaling_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items, "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 1),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "tracemalloc_peak_kb": round(self.tracemalloc_peak_kb, 2),
            "linear_scaling_ratio": round(self.linear_scaling_ratio, 3),
        }
