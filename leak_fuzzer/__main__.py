# -*- coding: utf-8 -*-
"""CLI entry point for leak_fuzzer demo."""
from __future__ import annotations

import sys
import numpy as np

from .fuzzer import audit_suite, format_audit_table


def _leaky_full_sample_zscore(x: np.ndarray) -> np.ndarray:
    """Classic bug: normalizing across the entire backtest history leaks future mean/std."""
    return (x - np.mean(x, axis=0, keepdims=True)) / (np.std(x, axis=0, keepdims=True) + 1e-8)


def _leaky_full_period_svd_resid(x: np.ndarray) -> np.ndarray:
    """Subtle bug: full-period SVD/PCA removes a market factor estimated using future days."""
    xc = x - np.mean(x, axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    v0 = vt[0]
    return xc - np.outer(xc @ v0, v0)


def _leaky_centered_ma(x: np.ndarray) -> np.ndarray:
    """Classic bug: centered moving average peeks at t+1."""
    out = x.copy()
    out[1:-1] = (x[:-2] + x[1:-1] + x[2:]) / 3.0
    return out


def main(argv: list[str] | None = None) -> int:
    from causal_ops import op_cs_zscore, op_pca_resid, op_ts_ema, op_ts_zscore

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(100, 30))

    suite = {
        "leaky_full_sample_zscore": _leaky_full_sample_zscore,
        "leaky_full_period_svd": _leaky_full_period_svd_resid,
        "leaky_centered_ma": _leaky_centered_ma,
        "causal_ts_zscore(20)": lambda a: op_ts_zscore(a, 20),
        "causal_oja_pca_resid": op_pca_resid,
        "causal_ts_ema(20)": lambda a: op_ts_ema(a, 20),
        "causal_cs_zscore": op_cs_zscore,
    }
    reports = audit_suite(suite, x)
    print(format_audit_table(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
