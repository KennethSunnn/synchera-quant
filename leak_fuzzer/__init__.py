# -*- coding: utf-8 -*-
"""Bit-exact look-ahead / future-leakage fuzzer for quantitative factors and signals."""

from .fuzzer import (
    FutureLeakError,
    LeakReport,
    assert_no_future_leak,
    audit_suite,
    format_audit_table,
    fuzz_lookahead,
)

__all__ = [
    "FutureLeakError",
    "LeakReport",
    "assert_no_future_leak",
    "audit_suite",
    "format_audit_table",
    "fuzz_lookahead",
]
