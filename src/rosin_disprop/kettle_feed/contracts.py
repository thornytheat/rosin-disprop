"""Public contracts for stirred-vat batch intake, windowing, and padding masks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VatChargeRecord:
    """Single rosin disproportionation vat charge and lab assay observation."""

    batch_ticket: str
    vat_code: str
    assay_ts: int
    acid_number: float
    softening_c: float
    pd_carbon_pct: float
    abietic_ratio: float
    stirrer_rpm: float
    dehydro_yield: float
    sample_weight: float = 1.0

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "VatChargeRecord":
        weight = float(payload.get("sample_weight", 1.0))
        if weight < 0.0:
            raise ValueError(f"sample_weight must be non-negative: {weight}")
        return cls(
            batch_ticket=str(payload["batch_ticket"]),
            vat_code=str(payload["vat_code"]),
            assay_ts=int(payload["assay_ts"]),
            acid_number=float(payload["acid_number"]),
            softening_c=float(payload["softening_c"]),
            pd_carbon_pct=float(payload["pd_carbon_pct"]),
            abietic_ratio=float(payload["abietic_ratio"]),
            stirrer_rpm=float(payload["stirrer_rpm"]),
            dehydro_yield=float(payload["dehydro_yield"]),
            sample_weight=weight,
        )


@dataclass(frozen=True)
class WindowPolicy:
    """Strict half-open reaction sampling window [window_start_ts, window_end_ts)."""

    window_start_ts: int
    window_end_ts: int

    def __post_init__(self) -> None:
        if self.window_end_ts <= self.window_start_ts:
            raise ValueError("window_end_ts must exceed window_start_ts")

    def contains(self, assay_ts: int) -> bool:
        return self.window_start_ts <= assay_ts < self.window_end_ts


@dataclass(frozen=True)
class FramedSlot:
    """Either a live vat record or an explicit zero-weight empty-vat padding slot."""

    record: VatChargeRecord
    is_padding: bool
    mask_weight: float
    canonical_key: str


@dataclass(frozen=True)
class KettleMicroBatch:
    """Fixed-width or variable micro-batch containing live and padded slots."""

    micro_batch_id: str
    shard_id: str
    slots: tuple[FramedSlot, ...]
    active_count: int
    padding_count: int


@dataclass(frozen=True)
class ShardPartition:
    """Per-shard grouping of micro-batches plus window drop accounting."""

    shard_id: str
    vat_codes: tuple[str, ...]
    micro_batches: tuple[KettleMicroBatch, ...]
    dropped_out_of_window: int
