# -*- coding: utf-8 -*-
"""Bit-exact future-leakage fuzzer for quantitative research pipelines.

Core principle (Causality Invariant):
    For any causal factor or signal transform F(X_1, ..., X_k) operating on time-indexed
    arrays of shape (T,) or (T, N), mutating ANY values strictly after time t_cut
    (i.e. indices t > t_cut) MUST produce bit-identical outputs on indices 0..t_cut.

If output[:t_cut + 1] drifts by even 1e-12 when future rows are perturbed, the transform
has a look-ahead bias (e.g. full-sample Z-score, full-period SVD/PCA, centered rolling
windows, or accidental negative shifts).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class FutureLeakError(AssertionError):
    """Raised when a factor or signal function leaks future information into past timestamps."""

    def __init__(self, report: "LeakReport") -> None:
        self.report = report
        super().__init__(report.summary())


@dataclass
class LeakReport:
    """Structured result from running bit-exact look-ahead fuzzing on a callable."""

    name: str
    passed: bool
    shape: Tuple[int, ...]
    cut_points_tested: List[int] = field(default_factory=list)
    leaked_cuts: List[Tuple[int, int, float]] = field(default_factory=list)
    first_leak_t: Optional[int] = None
    max_abs_diff: float = 0.0
    nan_or_inf_detected: bool = False
    atol: float = 1e-12

    def summary(self) -> str:
        label = self.name or "<callable>"
        if self.passed:
            return (
                f"[PASS] {label} | shape={self.shape} | "
                f"cuts={self.cut_points_tested} | max_diff={self.max_abs_diff:.2e} <= {self.atol:.0e}"
            )
        details = ", ".join(
            f"cut={c}(first_t={ft}, diff={d:.3e})" for c, ft, d in self.leaked_cuts
        )
        return (
            f"[LEAK] {label} | shape={self.shape} | first_leak_t={self.first_leak_t} | "
            f"max_diff={self.max_abs_diff:.3e} > {self.atol:.0e} | {details}"
        )


def _default_cut_points(T: int, n_cuts: int = 4) -> List[int]:
    if T < 4:
        raise ValueError(f"Time dimension T must be >= 4 to fuzz look-ahead, got T={T}")
    fracs = np.linspace(0.25, 0.80, max(1, int(n_cuts)))
    cuts = sorted({int(np.clip(round(f * (T - 1)), 1, T - 2)) for f in fracs})
    return cuts


def _mutate_future(
    arrays: Sequence[np.ndarray],
    t_cut: int,
    rng: np.random.Generator,
    mode: int,
) -> List[np.ndarray]:
    mutated: List[np.ndarray] = []
    for arr in arrays:
        copy = np.array(arr, dtype=np.float64, copy=True)
        tail_shape = copy[t_cut + 1 :].shape
        if mode == 0:
            # Large random shock to expose global mean/std/PCA/SVD/quantile leaks
            scale = max(float(np.nanstd(copy[: t_cut + 1])), 1.0)
            copy[t_cut + 1 :] = rng.uniform(-50.0 * scale, 50.0 * scale, size=tail_shape)
        else:
            # Sign flip + constant offset to expose symmetric-distribution cancellations
            copy[t_cut + 1 :] = -2.5 * np.nan_to_num(copy[t_cut + 1 :], nan=0.0) + 17.3
        mutated.append(copy)
    return mutated


def _compare_prefix(orig: np.ndarray, mut: np.ndarray, t_cut: int, atol: float, rtol: float) -> Tuple[bool, Optional[int], float]:
    p1 = np.asarray(orig[: t_cut + 1], dtype=np.float64)
    p2 = np.asarray(mut[: t_cut + 1], dtype=np.float64)
    if p1.shape != p2.shape:
        return False, 0, float("inf")

    nan1 = np.isnan(p1)
    nan2 = np.isnan(p2)
    nan_mismatch = nan1 ^ nan2

    both_valid = ~(nan1 | nan2)
    diff = np.zeros_like(p1, dtype=np.float64)
    if np.any(both_valid):
        diff[both_valid] = np.abs(p1[both_valid] - p2[both_valid])
    if np.any(nan_mismatch):
        diff[nan_mismatch] = float("inf")

    tol = atol + rtol * np.abs(np.nan_to_num(p1, nan=0.0))
    bad = (diff > tol) | nan_mismatch
    max_diff = float(np.max(diff)) if diff.size else 0.0
    if not np.any(bad):
        return True, None, max_diff

    bad_axes = tuple(range(1, bad.ndim))
    bad_t = np.any(bad, axis=bad_axes) if bad_axes else bad
    first_t = int(np.argmax(bad_t))
    return False, first_t, max_diff


def fuzz_lookahead(
    fn: Callable[..., np.ndarray],
    *inputs: np.ndarray,
    cut_points: Optional[Iterable[int]] = None,
    n_cuts: int = 4,
    atol: float = 1e-12,
    rtol: float = 0.0,
    seed: int = 20261207,
    name: str = "",
) -> LeakReport:
    """Fuzz a factor/signal transform across multiple time cuts to detect look-ahead bias.

    Parameters
    ----------
    fn : callable
        Transform mapping ``(*inputs)`` to a numpy array whose axis 0 is time ``T``.
    *inputs : np.ndarray
        One or more time-aligned input arrays with matching length ``T`` along axis 0.
    cut_points : iterable of int, optional
        Explicit time indices ``t_cut`` after which future rows are perturbed.
    n_cuts : int, default 4
        Number of auto-selected cut points if ``cut_points`` is not provided.
    atol : float, default 1e-12
        Maximum allowed absolute drift on ``0..t_cut``.
    rtol : float, default 0.0
        Maximum allowed relative drift on ``0..t_cut``.
    seed : int
        Deterministic RNG seed for reproducible fuzzing.
    name : str, optional
        Display name in reports (defaults to ``fn.__name__``).
    """
    if not inputs:
        raise ValueError("At least one time-series input array is required.")

    base_inputs = [np.asarray(x, dtype=np.float64) for x in inputs]
    T = int(base_inputs[0].shape[0])
    for idx, arr in enumerate(base_inputs):
        if arr.ndim < 1 or arr.shape[0] != T:
            raise ValueError(f"Input #{idx} has shape {arr.shape}, expected leading time dimension T={T}")

    cuts = sorted({int(c) for c in cut_points}) if cut_points is not None else _default_cut_points(T, n_cuts)
    for c in cuts:
        if not (0 <= c < T - 1):
            raise ValueError(f"Cut point {c} out of valid range [0, {T - 2}]")

    orig = np.asarray(fn(*base_inputs), dtype=np.float64)
    if orig.shape[0] != T:
        raise ValueError(f"Output shape {orig.shape} does not preserve time dimension T={T}")

    rng = np.random.default_rng(seed)
    leaked_cuts: List[Tuple[int, int, float]] = []
    worst_diff = 0.0
    earliest_leak: Optional[int] = None

    for c in cuts:
        cut_failed = False
        cut_first_t: Optional[int] = None
        cut_max_diff = 0.0
        for mode in (0, 1):
            mut_inputs = _mutate_future(base_inputs, c, rng, mode=mode)
            mut_out = np.asarray(fn(*mut_inputs), dtype=np.float64)
            ok, ft, md = _compare_prefix(orig, mut_out, c, atol=atol, rtol=rtol)
            cut_max_diff = max(cut_max_diff, md)
            if not ok:
                cut_failed = True
                if ft is not None and (cut_first_t is None or ft < cut_first_t):
                    cut_first_t = ft
        worst_diff = max(worst_diff, cut_max_diff)
        if cut_failed and cut_first_t is not None:
            leaked_cuts.append((c, cut_first_t, cut_max_diff))
            if earliest_leak is None or cut_first_t < earliest_leak:
                earliest_leak = cut_first_t

    return LeakReport(
        name=name or getattr(fn, "__name__", "<callable>"),
        passed=len(leaked_cuts) == 0,
        shape=tuple(orig.shape),
        cut_points_tested=cuts,
        leaked_cuts=leaked_cuts,
        first_leak_t=earliest_leak,
        max_abs_diff=worst_diff,
        nan_or_inf_detected=bool(not np.isfinite(orig).all()),
        atol=atol,
    )


def assert_no_future_leak(
    fn: Callable[..., np.ndarray],
    *inputs: np.ndarray,
    cut_points: Optional[Iterable[int]] = None,
    n_cuts: int = 4,
    atol: float = 1e-12,
    rtol: float = 0.0,
    seed: int = 20261207,
    name: str = "",
) -> LeakReport:
    """Assert that ``fn`` has zero look-ahead leakage; raises ``FutureLeakError`` on violation."""
    report = fuzz_lookahead(
        fn,
        *inputs,
        cut_points=cut_points,
        n_cuts=n_cuts,
        atol=atol,
        rtol=rtol,
        seed=seed,
        name=name,
    )
    if not report.passed:
        raise FutureLeakError(report)
    return report


def audit_suite(
    factors: Dict[str, Callable[..., np.ndarray]],
    *inputs: np.ndarray,
    cut_points: Optional[Iterable[int]] = None,
    n_cuts: int = 4,
    atol: float = 1e-12,
    seed: int = 20261207,
) -> List[LeakReport]:
    """Run look-ahead fuzzing across a dictionary of named factor functions."""
    reports: List[LeakReport] = []
    for factor_name, fn in factors.items():
        reports.append(
            fuzz_lookahead(
                fn,
                *inputs,
                cut_points=cut_points,
                n_cuts=n_cuts,
                atol=atol,
                seed=seed,
                name=factor_name,
            )
        )
    return reports


def format_audit_table(reports: Sequence[LeakReport]) -> str:
    """Format a clean ASCII summary table for terminal or CI output."""
    header = f"{'STATUS':<8} {'FACTOR':<28} {'FIRST_LEAK_T':<14} {'MAX_DRIFT':<12}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        status = "PASS" if r.passed else "LEAK"
        ft = "-" if r.first_leak_t is None else str(r.first_leak_t)
        lines.append(f"{status:<8} {r.name[:28]:<28} {ft:<14} {r.max_abs_diff:<12.2e}")
    passed = sum(1 for r in reports if r.passed)
    lines.append(sep)
    lines.append(f"Summary: {passed}/{len(reports)} passed | {len(reports) - passed} leaked")
    return "\n".join(lines)
