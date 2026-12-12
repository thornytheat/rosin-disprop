"""Deterministic window slicing, canonical sharding, and empty-vat padding."""

from __future__ import annotations

import hashlib
from typing import Iterable

from .contracts import (
    FramedSlot,
    KettleMicroBatch,
    ShardPartition,
    VatChargeRecord,
    WindowPolicy,
)


def make_padding_slot(shard_id: str, pad_index: int) -> FramedSlot:
    """Create a zero-weight empty-vat padding slot that carries no signal."""
    dummy = VatChargeRecord(
        batch_ticket=f"__PAD__:{shard_id}:{pad_index:04d}",
        vat_code="VAT-PAD",
        assay_ts=0,
        acid_number=0.0,
        softening_c=0.0,
        pd_carbon_pct=0.0,
        abietic_ratio=0.0,
        stirrer_rpm=0.0,
        dehydro_yield=0.0,
        sample_weight=0.0,
    )
    return FramedSlot(
        record=dummy,
        is_padding=True,
        mask_weight=0.0,
        canonical_key=dummy.batch_ticket,
    )


def filter_window(
    records: Iterable[VatChargeRecord],
    policy: WindowPolicy | None,
) -> tuple[list[VatChargeRecord], int]:
    """Apply strict half-open [start, end) cutoff and return kept records + drop count."""
    kept: list[VatChargeRecord] = []
    dropped = 0
    for rec in records:
        if policy is not None and not policy.contains(rec.assay_ts):
            dropped += 1
            continue
        if rec.sample_weight < 0.0:
            raise ValueError(f"Negative sample_weight on ticket {rec.batch_ticket}")
        kept.append(rec)
    return kept, dropped


def build_micro_batches(
    records: list[VatChargeRecord],
    *,
    shard_id: str,
    micro_batch_size: int,
    pad_to_multiple: bool = False,
    extra_padding_slots: int = 0,
    canonical_sort: bool = False,
) -> tuple[KettleMicroBatch, ...]:
    """Slice records into micro-batches with optional empty-vat padding masks."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    ordered = (
        sorted(records, key=lambda r: (r.batch_ticket, r.vat_code, r.assay_ts))
        if canonical_sort
        else list(records)
    )
    slots: list[FramedSlot] = [
        FramedSlot(
            record=rec,
            is_padding=False,
            mask_weight=rec.sample_weight,
            canonical_key=rec.batch_ticket,
        )
        for rec in ordered
    ]
    pad_cursor = 0
    if extra_padding_slots > 0:
        for _ in range(extra_padding_slots):
            slots.append(make_padding_slot(shard_id, pad_cursor))
            pad_cursor += 1
    if pad_to_multiple and slots:
        rem = len(slots) % micro_batch_size
        if rem != 0:
            for _ in range(micro_batch_size - rem):
                slots.append(make_padding_slot(shard_id, pad_cursor))
                pad_cursor += 1

    batches: list[KettleMicroBatch] = []
    for idx in range(0, len(slots), micro_batch_size):
        chunk = tuple(slots[idx : idx + micro_batch_size])
        active_cnt = sum(1 for s in chunk if not s.is_padding and s.mask_weight > 0.0)
        pad_cnt = len(chunk) - active_cnt
        batches.append(
            KettleMicroBatch(
                micro_batch_id=f"{shard_id}-mb{idx // micro_batch_size:04d}",
                shard_id=shard_id,
                slots=chunk,
                active_count=active_cnt,
                padding_count=pad_cnt,
            )
        )
    return tuple(batches)


def assign_shard_index(vat_code: str, shard_count: int) -> int:
    """Map a stirred vat code deterministically to a shard bucket."""
    if shard_count <= 1:
        return 0
    digest = hashlib.blake2b(vat_code.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % shard_count


def partition_into_shards(
    records: list[VatChargeRecord],
    *,
    shard_count: int,
    micro_batch_size: int,
    dropped_out_of_window: int,
    pad_to_multiple: bool = True,
    extra_padding_per_shard: int = 0,
    group_by_vat: bool = False,
) -> tuple[ShardPartition, ...]:
    """Distribute records into deterministic shards and frame micro-batches."""
    buckets: dict[str, list[VatChargeRecord]] = {}
    if group_by_vat:
        for rec in records:
            buckets.setdefault(f"shard-{rec.vat_code}", []).append(rec)
    else:
        for rec in records:
            s_idx = assign_shard_index(rec.vat_code, shard_count)
            buckets.setdefault(f"shard-{s_idx:02d}", []).append(rec)

    partitions: list[ShardPartition] = []
    for shard_id in sorted(buckets):
        shard_recs = buckets[shard_id]
        vats = tuple(sorted({r.vat_code for r in shard_recs}))
        mbs = build_micro_batches(
            shard_recs,
            shard_id=shard_id,
            micro_batch_size=micro_batch_size,
            pad_to_multiple=pad_to_multiple,
            extra_padding_slots=extra_padding_per_shard,
            canonical_sort=True,
        )
        partitions.append(
            ShardPartition(
                shard_id=shard_id,
                vat_codes=vats,
                micro_batches=mbs,
                dropped_out_of_window=dropped_out_of_window,
            )
        )
    return tuple(partitions)
