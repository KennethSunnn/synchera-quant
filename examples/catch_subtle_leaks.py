# -*- coding: utf-8 -*-
"""Runnable example: catching subtle look-ahead bugs in quantitative research.

Run:
    python examples/catch_subtle_leaks.py
"""
import numpy as np

from causal_ops import op_cs_zscore, op_pca_resid, op_ts_ema, op_ts_zscore
from leak_fuzzer import audit_suite, format_audit_table


def buggy_full_sample_zscore(x: np.ndarray) -> np.ndarray:
    """Common mistake: standardizing over the whole dataset leaks future mean & std."""
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)


def buggy_full_period_pca_neutralize(x: np.ndarray) -> np.ndarray:
    """Subtle mistake: SVD/PCA fit on the full backtest matrix leaks future eigenvectors."""
    xc = x - x.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    v0 = vt[0]
    return xc - np.outer(xc @ v0, v0)


def buggy_centered_rolling_mean(x: np.ndarray) -> np.ndarray:
    """Classic pandas rolling(..., center=True) equivalent that peeks at t+1."""
    out = x.copy()
    out[1:-1] = (x[:-2] + x[1:-1] + x[2:]) / 3.0
    return out


def main() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.02, size=(120, 40))

    suite = {
        "buggy_full_sample_zscore": buggy_full_sample_zscore,
        "buggy_full_period_svd_pca": buggy_full_period_pca_neutralize,
        "buggy_centered_rolling": buggy_centered_rolling_mean,
        "causal_ts_zscore(20)": lambda a: op_ts_zscore(a, 20),
        "causal_oja_pca_resid": op_pca_resid,
        "causal_ts_ema(20)": lambda a: op_ts_ema(a, 20),
        "causal_cs_zscore": op_cs_zscore,
    }

    print("=== Bit-Exact Look-Ahead Bias Audit ===")
    reports = audit_suite(suite, returns)
    print(format_audit_table(reports))


if __name__ == "__main__":
    main()
