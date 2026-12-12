"""Public contracts for rosin feature normalization and fault masking."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, ...] = (
    "acid_number",
    "softening_c",
    "pd_carbon_pct",
    "abietic_ratio",
    "stirrer_rpm",
)


@dataclass(frozen=True)
class FeatureNormProfile:
    """Reference center and scale statistics for the five stirred-vat features."""

    means: tuple[float, float, float, float, float]
    stds: tuple[float, float, float, float, float]
    min_std_floor: float = 1e-9

    @classmethod
    def plant_default(cls) -> "FeatureNormProfile":
        return cls(
            means=(166.0, 77.5, -2.65, -1.05, 160.0),
            stds=(5.5, 3.8, 0.35, 0.30, 35.0),
            min_std_floor=1e-9,
        )


@dataclass(frozen=True)
class ScaledVatVector:
    """Scaled feature vector with explicit validity masks and rule version stamp."""

    batch_ticket: str
    vat_code: str
    rule_version: str
    features: tuple[float, float, float, float, float]
    feature_mask: tuple[float, float, float, float, float]
    dehydro_yield: float
    effective_weight: float
    is_padding: bool
    fault_fields: tuple[str, ...]


@dataclass(frozen=True)
class ScaleBatchReport:
    """Scaled micro-batch payload plus sentinel and zero-variance diagnostics."""

    micro_batch_id: str
    shard_id: str
    rule_version: str
    vectors: tuple[ScaledVatVector, ...]
    active_count: int
    padding_count: int
    fault_sensor_hits: int
    zero_var_clamped_dims: tuple[str, ...]
