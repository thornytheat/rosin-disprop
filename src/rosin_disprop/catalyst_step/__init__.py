"""Micro-batch gradient accumulation, global L2 clipping, and catalyst decay stepping."""

from .contracts import (
    AccumulationBuffer,
    StepCommitResult,
    StepScheduleConfig,
    VersionMismatchError,
)
from .service import CatalystStepService

__all__ = [
    "AccumulationBuffer",
    "CatalystStepService",
    "StepCommitResult",
    "StepScheduleConfig",
    "VersionMismatchError",
]
