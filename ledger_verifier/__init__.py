# -*- coding: utf-8 -*-
"""SynchEra Tamper-Evident Forward Ledger Verifier (zero third-party dependencies)."""

from .hash_chain import (
    GENESIS_HASH,
    VerificationResult,
    append_record,
    compute_record_hash,
    verify_ledger,
    verify_records,
)

__all__ = [
    "GENESIS_HASH",
    "VerificationResult",
    "append_record",
    "compute_record_hash",
    "verify_ledger",
    "verify_records",
]
