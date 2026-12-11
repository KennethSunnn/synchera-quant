# -*- coding: utf-8 -*-
"""Causal-by-construction quantitative math primitives (Pure NumPy, zero look-ahead).

Every operator in this package satisfies the causality invariant:
    output[t] depends ONLY on input[0..t].
"""

from .primitives import (
    ALLOWED_TS_WINDOWS,
    PRIMITIVE_SPECS,
    GraphContext,
    build_primitive_table,
    make_graph_ops,
    op_clip_z,
    op_cs_demean,
    op_cs_rank,
    op_cs_resid,
    op_cs_zscore,
    op_log1p_abs,
    op_pca_resid,
    op_pow_sign,
    op_sign,
    op_ts_accel,
    op_ts_beta,
    op_ts_corr,
    op_ts_diff,
    op_ts_ema,
    op_ts_rank,
    op_ts_std,
    op_ts_zscore,
    op_where,
)

__all__ = [
    "ALLOWED_TS_WINDOWS",
    "PRIMITIVE_SPECS",
    "GraphContext",
    "build_primitive_table",
    "make_graph_ops",
    "op_clip_z",
    "op_cs_demean",
    "op_cs_rank",
    "op_cs_resid",
    "op_cs_zscore",
    "op_log1p_abs",
    "op_pca_resid",
    "op_pow_sign",
    "op_sign",
    "op_ts_accel",
    "op_ts_beta",
    "op_ts_corr",
    "op_ts_diff",
    "op_ts_ema",
    "op_ts_rank",
    "op_ts_std",
    "op_ts_zscore",
    "op_where",
]
