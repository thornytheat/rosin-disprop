"""Batch intake, half-open reaction window cutoff, sharding, and padding mask framing."""

from .contracts import (
    FramedSlot,
    KettleMicroBatch,
    ShardPartition,
    VatChargeRecord,
    WindowPolicy,
)
from .service import KettleFeedService

__all__ = [
    "FramedSlot",
    "KettleFeedService",
    "KettleMicroBatch",
    "ShardPartition",
    "VatChargeRecord",
    "WindowPolicy",
]
