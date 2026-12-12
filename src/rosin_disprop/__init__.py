"""Batch-invariant micro-batch gradient accumulation for rosin disproportionation."""

from .rosin_verify.service import RosinVerifyService, generate_sample_charges
from .vat_checkpoint.service import VatCheckpointService

__version__ = "0.1.0"

__all__ = [
    "RosinVerifyService",
    "VatCheckpointService",
    "__version__",
    "generate_sample_charges",
]
