"""Shifted-origin high-precision scaling, sentinel isolation, and zero-variance guards."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Iterable

from rosin_disprop.kettle_feed.contracts import FramedSlot
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec

from .contracts import FEATURE_NAMES, FeatureNormProfile, ScaledVatVector

SENTINEL_VALUES: frozenset[float] = frozenset({-999.0, -9999.0, 9999.0})
PHYSICAL_BOUNDS: tuple[tuple[float, float], ...] = (
    (80.0, 240.0),   # acid_number (mg KOH/g)
    (35.0, 130.0),   # softening_c (deg C)
    (0.0, 2.5),      # pd_carbon_pct (wt%)
    (0.0, 1.0),      # abietic_ratio (fraction)
    (10.0, 600.0),   # stirrer_rpm (rpm)
)


def is_fault_reading(value: float, dim_index: int) -> bool:
    """Detect instrument fault sentinels, NaN/Inf, or impossible physical values."""
    if not math.isfinite(value) or value in SENTINEL_VALUES:
        return True
    low, high = PHYSICAL_BOUNDS[dim_index]
    return value < low or value > high


def transform_raw_dim(value: float, dim_index: int, catalyst_floor: float) -> float:
    """Apply clamped log-domain scaling on catalyst/abietic ratios and identity elsewhere."""
    if dim_index in (2, 3):
        safe_floor = max(catalyst_floor, 1e-9)
        return math.log(max(value, safe_floor))
    return value


def extract_raw_tuple(slot: FramedSlot) -> tuple[float, float, float, float, float]:
    rec = slot.record
    return (
        rec.acid_number,
        rec.softening_c,
        rec.pd_carbon_pct,
        rec.abietic_ratio,
        rec.stirrer_rpm,
    )


def compute_shifted_profile(
    slots: Iterable[FramedSlot],
    rule: RuleVersionSpec,
    min_std_floor: float = 1e-9,
) -> FeatureNormProfile:
    """Estimate mean/std using anchor-shifted Decimal sums to prevent cancellation."""
    getcontext().prec = 34
    per_dim_values: list[list[tuple[str, Decimal]]] = [[] for _ in range(5)]
    for slot in slots:
        if slot.is_padding or slot.mask_weight <= 0.0:
            continue
        raw = extract_raw_tuple(slot)
        for idx, val in enumerate(raw):
            if is_fault_reading(val, idx):
                continue
            transformed = transform_raw_dim(val, idx, rule.catalyst_floor)
            per_dim_values[idx].append((slot.canonical_key, Decimal(str(transformed))))

    means: list[float] = []
    stds: list[float] = []
    defaults = FeatureNormProfile.plant_default()
    for idx in range(5):
        items = sorted(per_dim_values[idx], key=lambda pair: pair[0])
        if not items:
            means.append(defaults.means[idx])
            stds.append(defaults.stds[idx])
            continue
        anchor = items[0][1]
        n = Decimal(len(items))
        sum_dx = Decimal(0)
        sum_dx2 = Decimal(0)
        for _, dec_val in items:
            dx = dec_val - anchor
            sum_dx += dx
            sum_dx2 += dx * dx
        mean_dx = sum_dx / n
        var_dec = max(Decimal(0), (sum_dx2 / n) - (mean_dx * mean_dx))
        mean_val = float(anchor + mean_dx)
        std_val = float(var_dec.sqrt())
        means.append(mean_val)
        stds.append(std_val if std_val >= min_std_floor else 0.0)

    return FeatureNormProfile(
        means=(means[0], means[1], means[2], means[3], means[4]),
        stds=(stds[0], stds[1], stds[2], stds[3], stds[4]),
        min_std_floor=min_std_floor,
    )


def scale_framed_slot(
    slot: FramedSlot,
    profile: FeatureNormProfile,
    rule: RuleVersionSpec,
) -> tuple[ScaledVatVector, tuple[str, ...]]:
    """Scale a single framed slot while strictly zeroing padding and faulty readings."""
    if slot.is_padding or slot.mask_weight <= 0.0:
        return (
            ScaledVatVector(
                batch_ticket=slot.record.batch_ticket,
                vat_code=slot.record.vat_code,
                rule_version=rule.version_id,
                features=(0.0, 0.0, 0.0, 0.0, 0.0),
                feature_mask=(0.0, 0.0, 0.0, 0.0, 0.0),
                dehydro_yield=0.0,
                effective_weight=0.0,
                is_padding=True,
                fault_fields=(),
            ),
            (),
        )

    rec = slot.record
    raw = extract_raw_tuple(slot)
    scaled: list[float] = []
    masks: list[float] = []
    faults: list[str] = []
    zero_var_dims: list[str] = []

    for idx, val in enumerate(raw):
        if is_fault_reading(val, idx):
            scaled.append(0.0)
            masks.append(0.0)
            faults.append(FEATURE_NAMES[idx])
            continue
        transformed = transform_raw_dim(val, idx, rule.catalyst_floor)
        std = profile.stds[idx]
        if not math.isfinite(std) or std < profile.min_std_floor:
            scaled.append(0.0)
            masks.append(1.0)
            zero_var_dims.append(FEATURE_NAMES[idx])
            continue
        z = (transformed - profile.means[idx]) / std
        if idx == 0:
            z *= rule.acid_scale_factor
        z_clamped = max(-8.0, min(8.0, z))
        scaled.append(z_clamped)
        masks.append(1.0)

    target_valid = (
        math.isfinite(rec.dehydro_yield)
        and rec.dehydro_yield not in SENTINEL_VALUES
        and 0.0 <= rec.dehydro_yield <= 1.0
    )
    if not target_valid:
        faults.append("dehydro_yield")

    eff_weight = slot.mask_weight if target_valid else 0.0
    return (
        ScaledVatVector(
            batch_ticket=rec.batch_ticket,
            vat_code=rec.vat_code,
            rule_version=rule.version_id,
            features=(scaled[0], scaled[1], scaled[2], scaled[3], scaled[4]),
            feature_mask=(masks[0], masks[1], masks[2], masks[3], masks[4]),
            dehydro_yield=rec.dehydro_yield if target_valid else 0.0,
            effective_weight=eff_weight,
            is_padding=False,
            fault_fields=tuple(faults),
        ),
        tuple(zero_var_dims),
    )
