"""Facade service for scaling rosin micro-batches and fitting shifted profiles."""

from __future__ import annotations

from typing import Iterable

from rosin_disprop.kettle_feed.contracts import FramedSlot, KettleMicroBatch
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec

from .contracts import FeatureNormProfile, ScaleBatchReport
from .shift_normalizer import compute_shifted_profile, scale_framed_slot


class ResinScaleService:
    """Applies rule-versioned feature scaling with sentinel and padding isolation."""

    def __init__(self, default_profile: FeatureNormProfile | None = None) -> None:
        self._default_profile = default_profile or FeatureNormProfile.plant_default()

    @property
    def default_profile(self) -> FeatureNormProfile:
        return self._default_profile

    def fit_profile(
        self,
        slots: Iterable[FramedSlot],
        rule: RuleVersionSpec,
        min_std_floor: float = 1e-9,
    ) -> FeatureNormProfile:
        return compute_shifted_profile(slots, rule=rule, min_std_floor=min_std_floor)

    def scale_micro_batch(
        self,
        micro_batch: KettleMicroBatch,
        rule: RuleVersionSpec,
        profile: FeatureNormProfile | None = None,
    ) -> ScaleBatchReport:
        active_profile = profile or self._default_profile
        vectors = []
        fault_hits = 0
        zero_var_set: set[str] = set()
        active_cnt = 0
        pad_cnt = 0
        for slot in micro_batch.slots:
            vec, zv_dims = scale_framed_slot(slot, active_profile, rule)
            vectors.append(vec)
            fault_hits += len(vec.fault_fields)
            zero_var_set.update(zv_dims)
            if vec.is_padding or vec.effective_weight <= 0.0:
                pad_cnt += 1
            else:
                active_cnt += 1
        return ScaleBatchReport(
            micro_batch_id=micro_batch.micro_batch_id,
            shard_id=micro_batch.shard_id,
            rule_version=rule.version_id,
            vectors=tuple(vectors),
            active_count=active_cnt,
            padding_count=pad_cnt,
            fault_sensor_hits=fault_hits,
            zero_var_clamped_dims=tuple(sorted(zero_var_set)),
        )

    def scale_many(
        self,
        micro_batches: Iterable[KettleMicroBatch],
        rule: RuleVersionSpec,
        profile: FeatureNormProfile | None = None,
    ) -> tuple[ScaleBatchReport, ...]:
        return tuple(
            self.scale_micro_batch(mb, rule=rule, profile=profile)
            for mb in micro_batches
        )
