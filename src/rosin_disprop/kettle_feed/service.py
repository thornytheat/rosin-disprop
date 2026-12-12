"""Service facade for stirred-vat intake, reaction windowing, and sharding."""

from __future__ import annotations

from typing import Iterable

from .batch_framer import build_micro_batches, filter_window, partition_into_shards
from .contracts import KettleMicroBatch, ShardPartition, VatChargeRecord, WindowPolicy


class KettleFeedService:
    """Prepares clean, window-bounded micro-batches and multi-vat shard partitions."""

    def frame_batches(
        self,
        records: Iterable[VatChargeRecord],
        *,
        micro_batch_size: int = 8,
        window: WindowPolicy | None = None,
        shard_id: str = "shard-00",
        pad_to_multiple: bool = False,
        extra_padding_slots: int = 0,
        canonical_sort: bool = False,
    ) -> tuple[tuple[KettleMicroBatch, ...], int]:
        kept, dropped = filter_window(records, window)
        batches = build_micro_batches(
            kept,
            shard_id=shard_id,
            micro_batch_size=micro_batch_size,
            pad_to_multiple=pad_to_multiple,
            extra_padding_slots=extra_padding_slots,
            canonical_sort=canonical_sort,
        )
        return batches, dropped

    def shard_batches(
        self,
        records: Iterable[VatChargeRecord],
        *,
        shard_count: int = 3,
        micro_batch_size: int = 4,
        window: WindowPolicy | None = None,
        pad_to_multiple: bool = True,
        extra_padding_per_shard: int = 0,
        group_by_vat: bool = False,
    ) -> tuple[ShardPartition, ...]:
        kept, dropped = filter_window(records, window)
        return partition_into_shards(
            kept,
            shard_count=shard_count,
            micro_batch_size=micro_batch_size,
            dropped_out_of_window=dropped,
            pad_to_multiple=pad_to_multiple,
            extra_padding_per_shard=extra_padding_per_shard,
            group_by_vat=group_by_vat,
        )

    def frame_single_items(
        self,
        records: Iterable[VatChargeRecord],
        *,
        window: WindowPolicy | None = None,
    ) -> tuple[tuple[KettleMicroBatch, ...], int]:
        return self.frame_batches(
            records,
            micro_batch_size=1,
            window=window,
            shard_id="single",
            pad_to_multiple=False,
        )
