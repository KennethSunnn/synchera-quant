# -*- coding: utf-8 -*-
"""27 Causal-by-Construction Quantitative Math Primitives (Pure NumPy).

Categories:
1. Time-Series Calculus & Dynamics (8 ops, O(1) prefix-sum rolling):
   ts_diff, ts_accel, ts_ema, ts_std, ts_zscore, ts_rank, ts_corr, ts_beta
2. Linear Algebra, Online Causal PCA & Sparse Graph Propagation (6 ops):
   cs_resid, pca_resid (Oja online causal PCA), mat_peer, mat_up, mat_dn, mat_diff_peer
3. Cross-Sectional Statistics, Nonlinearities & Conditional Gating (13 ops):
   cs_rank, cs_zscore, cs_demean, sign, log1p_abs, clip_z, pow_sign, where,
   min, max, sqrt, abs, clip01

Design invariants:
- Pure NumPy (optional SciPy CSR acceleration for large graphs; zero pandas dependency).
- Strict causality: output[t] depends exclusively on input[0..t].
- Whitelisted rolling windows {5, 10, 20, 60} by default to discourage window overfitting
  (or pass snap_window=False for arbitrary integer windows).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from scipy import sparse as _sp
except Exception:
    _sp = None

ALLOWED_TS_WINDOWS = (5, 10, 20, 60)


@dataclass
class GraphContext:
    """Generic row-normalized sparse relation graph for cross-asset signal propagation.

    Pass peer (e.g. sector/supply-chain cluster) and directed upstream/downstream edges
    as ``(target_idx, source_idx)`` pairs. Row ``i`` averages its connected sources at each
    timestamp ``t`` independently (zero look-ahead).
    """

    n_nodes: int
    m_peer: object = None
    m_up: object = None
    m_dn: object = None
    has_peer: Optional[np.ndarray] = None
    has_up: Optional[np.ndarray] = None
    has_dn: Optional[np.ndarray] = None

    @classmethod
    def from_edges(
        cls,
        n_nodes: int,
        peer_edges: Optional[Iterable[Tuple[int, int]]] = None,
        up_edges: Optional[Iterable[Tuple[int, int]]] = None,
        down_edges: Optional[Iterable[Tuple[int, int]]] = None,
    ) -> "GraphContext":
        """Build a GraphContext from directed (target, source) edge lists."""
        mp, hp = _build_row_norm_matrix(n_nodes, list(peer_edges or ()))
        mu, hu = _build_row_norm_matrix(n_nodes, list(up_edges or ()))
        md, hd = _build_row_norm_matrix(n_nodes, list(down_edges or ()))
        return cls(
            n_nodes=n_nodes,
            m_peer=mp,
            m_up=mu,
            m_dn=md,
            has_peer=hp,
            has_up=hu,
            has_dn=hd,
        )


def _build_row_norm_matrix(n: int, edges: List[Tuple[int, int]]):
    """Build a row-normalized sparse operator from (target_row, source_col) directed edges."""
    has_mask = np.zeros(max(n, 0), dtype=bool)
    if not edges or n <= 0:
        return None, has_mask
    clean = [(int(r), int(c)) for r, c in edges if 0 <= int(r) < n and 0 <= int(c) < n]
    if not clean:
        return None, has_mask
    rows = np.fromiter((e[0] for e in clean), dtype=np.int32, count=len(clean))
    cols = np.fromiter((e[1] for e in clean), dtype=np.int32, count=len(clean))
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    has_mask = deg > 0
    vals = 1.0 / np.maximum(deg[rows], 1.0)
    if _sp is not None:
        return _sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64), has_mask
    return (rows, cols, vals, n), has_mask


def _sparse_mat_apply(x2d: np.ndarray, mat, has_mask: Optional[np.ndarray]) -> np.ndarray:
    """Apply cross-sectional graph propagation out[t] = M @ x[t]; isolated nodes keep x[t]."""
    if mat is None:
        return x2d.copy()
    x_clean = np.nan_to_num(x2d, nan=0.0, posinf=1.0, neginf=-1.0)
    if _sp is not None and _sp.issparse(mat):
        prop = x_clean @ mat.T
    else:
        rows, cols, vals, _ = mat
        prop = np.zeros_like(x_clean)
        # Pure-NumPy vectorized scatter-add across edges for all T timestamps
        np.add.at(prop, (slice(None), rows), x_clean[:, cols] * vals[None, :])
    if has_mask is not None:
        return np.where(has_mask[None, :], prop, x_clean)
    return prop


def _ensure_2d(x) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1, 1), True
    if arr.ndim == 1:
        return arr.reshape(1, -1), True
    return arr, False


def _restore_dim(arr2d: np.ndarray, was_1d: bool) -> np.ndarray:
    return arr2d[0] if was_1d else arr2d


def _resolve_window(d: int, snap_window: bool = True) -> int:
    dv = max(1, int(round(float(d))))
    if not snap_window:
        return dv
    return min(ALLOWED_TS_WINDOWS, key=lambda w: abs(w - dv))


def _rolling_sum_2d(a: np.ndarray, w: int) -> np.ndarray:
    """O(1) prefix-sum strictly causal rolling sum over [t-w+1 .. t]."""
    T, N = a.shape
    cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a, axis=0)])
    idx = np.arange(T)
    lo = np.maximum(0, idx + 1 - w)
    return cs[idx + 1] - cs[lo]


def _rolling_cnt_1d(T: int, w: int) -> np.ndarray:
    return np.minimum(np.arange(1, T + 1, dtype=np.float64), float(w))[:, None]


# ====================================================================
# 1. Time-Series Calculus & Dynamics (100% causal, <= t only)
# ====================================================================

def op_ts_diff(x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """First discrete derivative (velocity): x[t] - x[t-d]."""
    a, w1 = _ensure_2d(x)
    w = _resolve_window(d, snap_window)
    T = a.shape[0]
    out = np.zeros_like(a)
    if T > w:
        out[w:] = a[w:] - a[:-w]
    return _restore_dim(np.nan_to_num(out, nan=0.0), w1)


def op_ts_accel(x, d: int = 10, snap_window: bool = True) -> np.ndarray:
    """Second discrete derivative (acceleration / inflection): diff(diff(x, d), d)."""
    return op_ts_diff(op_ts_diff(x, d, snap_window), d, snap_window)


def op_ts_ema(x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal exponential moving average (equivalent to ewm(span=w, adjust=False))."""
    a, w1 = _ensure_2d(x)
    w = _resolve_window(d, snap_window)
    T = a.shape[0]
    if T <= 1:
        return _restore_dim(np.nan_to_num(a.copy(), nan=0.0), w1)
    alpha = 2.0 / (float(w) + 1.0)
    out = np.empty_like(a, dtype=np.float64)
    out[0] = np.nan_to_num(a[0], nan=0.0)
    for t in range(1, T):
        cur = np.where(np.isfinite(a[t]), a[t], out[t - 1])
        out[t] = alpha * cur + (1.0 - alpha) * out[t - 1]
    return _restore_dim(np.nan_to_num(out, nan=0.0), w1)


def op_ts_std(x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal rolling standard deviation via O(1) prefix sums."""
    a, w1 = _ensure_2d(x)
    w = _resolve_window(d, snap_window)
    a = np.nan_to_num(a, nan=0.0)
    T = a.shape[0]
    if T <= 1:
        return _restore_dim(np.zeros_like(a), w1)
    cnt = _rolling_cnt_1d(T, w)
    s1 = _rolling_sum_2d(a, w)
    s2 = _rolling_sum_2d(a * a, w)
    mean = s1 / cnt
    var = np.maximum(0.0, s2 / cnt - mean * mean)
    return _restore_dim(np.sqrt(var), w1)


def op_ts_zscore(x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal rolling z-score clipped to [-3, 3]."""
    a, w1 = _ensure_2d(x)
    w = _resolve_window(d, snap_window)
    a = np.nan_to_num(a, nan=0.0)
    T = a.shape[0]
    if T <= 1:
        return _restore_dim(np.zeros_like(a), w1)
    cnt = _rolling_cnt_1d(T, w)
    mean = _rolling_sum_2d(a, w) / cnt
    std = op_ts_std(a, w, snap_window=False)
    z = np.where(std > 1e-5, (a - mean) / np.maximum(std, 1e-5), 0.0)
    return _restore_dim(np.clip(z, -3.0, 3.0), w1)


def op_ts_rank(x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal rolling percentile rank of x[t] within [t-d+1 .. t] in [0, 1]."""
    a, w1 = _ensure_2d(x)
    w = _resolve_window(d, snap_window)
    a = np.nan_to_num(a, nan=0.0)
    T, N = a.shape
    if T <= 1:
        return _restore_dim(np.full_like(a, 0.5), w1)
    less_cnt = np.zeros((T, N), dtype=np.float64)
    eq_cnt = np.ones((T, N), dtype=np.float64)
    eff_w = min(w, T)
    for k in range(1, eff_w):
        diff = a[k:] - a[:-k]
        less_cnt[k:] += diff > 1e-12
        eq_cnt[k:] += np.abs(diff) <= 1e-12
    cnt = _rolling_cnt_1d(T, w)
    rank = (less_cnt + 0.5 * eq_cnt) / cnt
    return _restore_dim(np.clip(rank, 0.0, 1.0), w1)


def op_ts_corr(x, y, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal rolling Pearson correlation clipped to [-1, 1]."""
    ax, w1 = _ensure_2d(x)
    ay, _ = _ensure_2d(y)
    ax, ay = np.broadcast_arrays(np.nan_to_num(ax, nan=0.0), np.nan_to_num(ay, nan=0.0))
    w = _resolve_window(d, snap_window)
    T = ax.shape[0]
    if T <= 2:
        return _restore_dim(np.zeros_like(ax), w1)
    cnt = _rolling_cnt_1d(T, w)
    sx = _rolling_sum_2d(ax, w)
    sy = _rolling_sum_2d(ay, w)
    sxx = _rolling_sum_2d(ax * ax, w)
    syy = _rolling_sum_2d(ay * ay, w)
    sxy = _rolling_sum_2d(ax * ay, w)
    mx = sx / cnt
    my = sy / cnt
    vx = np.maximum(0.0, sxx / cnt - mx * mx)
    vy = np.maximum(0.0, syy / cnt - my * my)
    cov = sxy / cnt - mx * my
    denom = np.sqrt(vx * vy)
    corr = np.where(denom > 1e-6, cov / np.maximum(denom, 1e-6), 0.0)
    return _restore_dim(np.clip(corr, -1.0, 1.0), w1)


def op_ts_beta(y, x, d: int = 20, snap_window: bool = True) -> np.ndarray:
    """Causal rolling OLS slope cov(y, x) / var(x) clipped to [-3, 3]."""
    ay, w1 = _ensure_2d(y)
    ax, _ = _ensure_2d(x)
    ay, ax = np.broadcast_arrays(np.nan_to_num(ay, nan=0.0), np.nan_to_num(ax, nan=0.0))
    w = _resolve_window(d, snap_window)
    T = ax.shape[0]
    if T <= 2:
        return _restore_dim(np.zeros_like(ay), w1)
    cnt = _rolling_cnt_1d(T, w)
    sx = _rolling_sum_2d(ax, w)
    sy = _rolling_sum_2d(ay, w)
    sxx = _rolling_sum_2d(ax * ax, w)
    sxy = _rolling_sum_2d(ax * ay, w)
    mx = sx / cnt
    my = sy / cnt
    vx = np.maximum(0.0, sxx / cnt - mx * mx)
    cov = sxy / cnt - mx * my
    beta = np.where(vx > 1e-6, cov / np.maximum(vx, 1e-6), 0.0)
    return _restore_dim(np.clip(beta, -3.0, 3.0), w1)


# ====================================================================
# 2. Linear Algebra, Online Causal PCA & Sparse Graph Ops
# ====================================================================

def op_cs_resid(y, x) -> np.ndarray:
    """Daily cross-sectional orthogonal projection: residual of y regressed on x."""
    ay, w1 = _ensure_2d(y)
    ax, _ = _ensure_2d(x)
    ay, ax = np.broadcast_arrays(np.nan_to_num(ay, nan=0.0), np.nan_to_num(ax, nan=0.0))
    yc = ay - np.mean(ay, axis=1, keepdims=True)
    xc = ax - np.mean(ax, axis=1, keepdims=True)
    denom = np.sum(xc * xc, axis=1, keepdims=True)
    beta = np.where(denom > 1e-8, np.sum(yc * xc, axis=1, keepdims=True) / np.maximum(denom, 1e-8), 0.0)
    resid = yc - beta * xc
    return _restore_dim(np.nan_to_num(resid, nan=0.0), w1)


def op_pca_resid(x, alpha: float = 0.05) -> np.ndarray:
    """Causal online Oja PCA residualization (O(T*N), zero look-ahead).

    Unlike full-period SVD/PCA (which leaks future eigenvectors into day t),
    day t projects out the first principal component vector v_{t-1} learned strictly
    from days 0..t-1, then updates v_t via an Oja step for day t+1.
    """
    a, w1 = _ensure_2d(x)
    a = np.nan_to_num(a, nan=0.0)
    T, N = a.shape
    if N < 4:
        return _restore_dim(a - np.mean(a, axis=1, keepdims=True), w1)
    xc = a - np.mean(a, axis=1, keepdims=True)
    if T == 1:
        return _restore_dim(xc, w1)

    out = np.empty_like(xc)
    v = xc[0].copy()
    norm0 = float(np.linalg.norm(v))
    if norm0 > 1e-8:
        v /= norm0
    else:
        v = np.full(N, 1.0 / np.sqrt(N), dtype=np.float64)
    out[0] = xc[0]

    step = float(np.clip(alpha, 1e-3, 0.5))
    for t in range(1, T):
        row = xc[t]
        proj = float(np.dot(row, v))
        out[t] = row - proj * v
        sgn = 1.0 if proj >= 0.0 else -1.0
        v_new = (1.0 - step) * v + step * sgn * row
        nv = float(np.linalg.norm(v_new))
        if nv > 1e-8:
            v = v_new / nv
    return _restore_dim(np.nan_to_num(out, nan=0.0), w1)


def make_graph_ops(graph_ctx: Optional[GraphContext]) -> Dict[str, Callable]:
    """Create 4 sparse graph propagation operators bound to ``graph_ctx``."""

    def op_mat_peer(x) -> np.ndarray:
        a, w1 = _ensure_2d(x)
        if graph_ctx is None or graph_ctx.m_peer is None or a.shape[1] != graph_ctx.n_nodes:
            return _restore_dim(a.copy(), w1)
        return _restore_dim(_sparse_mat_apply(a, graph_ctx.m_peer, graph_ctx.has_peer), w1)

    def op_mat_up(x) -> np.ndarray:
        a, w1 = _ensure_2d(x)
        if graph_ctx is None or graph_ctx.m_up is None or a.shape[1] != graph_ctx.n_nodes:
            return _restore_dim(a.copy(), w1)
        return _restore_dim(_sparse_mat_apply(a, graph_ctx.m_up, graph_ctx.has_up), w1)

    def op_mat_dn(x) -> np.ndarray:
        a, w1 = _ensure_2d(x)
        if graph_ctx is None or graph_ctx.m_dn is None or a.shape[1] != graph_ctx.n_nodes:
            return _restore_dim(a.copy(), w1)
        return _restore_dim(_sparse_mat_apply(a, graph_ctx.m_dn, graph_ctx.has_dn), w1)

    def op_mat_diff_peer(x) -> np.ndarray:
        a, w1 = _ensure_2d(x)
        if graph_ctx is None or graph_ctx.m_peer is None or a.shape[1] != graph_ctx.n_nodes:
            return _restore_dim(np.zeros_like(a), w1)
        prop = _sparse_mat_apply(a, graph_ctx.m_peer, graph_ctx.has_peer)
        return _restore_dim(np.nan_to_num(a, nan=0.0) - prop, w1)

    return {
        "mat_peer": op_mat_peer,
        "mat_up": op_mat_up,
        "mat_dn": op_mat_dn,
        "mat_diff_peer": op_mat_diff_peer,
    }


# ====================================================================
# 3. Cross-Sectional Statistics & Conditional Gating
# ====================================================================

def _rank_row_pct(row: np.ndarray) -> np.ndarray:
    n = row.size
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    order = np.argsort(row, kind="mergesort")
    s = row[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s[1:] != s[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts + ends + 1.0)
    ranked_sorted = np.repeat(avg_ranks, ends - starts)
    out = np.empty(n, dtype=np.float64)
    out[order] = ranked_sorted / float(n)
    return out


def op_cs_rank(x) -> np.ndarray:
    """Daily cross-sectional percentile rank in (0, 1] with average tie-breaking."""
    a, w1 = _ensure_2d(x)
    a = np.nan_to_num(a, nan=0.0)
    T, N = a.shape
    if N <= 1:
        return _restore_dim(np.full_like(a, 0.5), w1)
    out = np.empty((T, N), dtype=np.float64)
    for t in range(T):
        out[t] = _rank_row_pct(a[t])
    return _restore_dim(out, w1)


def op_cs_zscore(x) -> np.ndarray:
    """Daily cross-sectional z-score clipped to [-3, 3]."""
    a, w1 = _ensure_2d(x)
    a = np.nan_to_num(a, nan=0.0)
    m = np.mean(a, axis=1, keepdims=True)
    s = np.std(a, axis=1, keepdims=True)
    z = np.where(s > 1e-6, (a - m) / np.maximum(s, 1e-6), 0.0)
    return _restore_dim(np.clip(z, -3.0, 3.0), w1)


def op_cs_demean(x) -> np.ndarray:
    """Daily cross-sectional demean."""
    a, w1 = _ensure_2d(x)
    a = np.nan_to_num(a, nan=0.0)
    return _restore_dim(a - np.mean(a, axis=1, keepdims=True), w1)


def op_sign(x) -> np.ndarray:
    return np.sign(np.asarray(x, dtype=np.float64))


def op_log1p_abs(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return np.sign(a) * np.log1p(np.abs(a))


def op_clip_z(x) -> np.ndarray:
    return np.tanh(np.asarray(x, dtype=np.float64))


def op_pow_sign(x, p: float = 2.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    pv = float(np.clip(float(p), 0.25, 3.0))
    return np.sign(a) * (np.abs(a) ** pv)


def op_where(cond, a, b) -> np.ndarray:
    """Conditional regime gate: selects a where cond > 0.5, else b."""
    c = np.asarray(cond, dtype=np.float64)
    return np.where(c > 0.5, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


PRIMITIVE_SPECS: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {
    "min": (2, 2, ()),
    "max": (2, 2, ()),
    "sqrt": (1, 1, ()),
    "abs": (1, 1, ()),
    "clip01": (1, 1, ()),
    "ts_diff": (1, 2, (1,)),
    "ts_accel": (1, 2, (1,)),
    "ts_ema": (1, 2, (1,)),
    "ts_std": (1, 2, (1,)),
    "ts_zscore": (1, 2, (1,)),
    "ts_rank": (1, 2, (1,)),
    "ts_corr": (2, 3, (2,)),
    "ts_beta": (2, 3, (2,)),
    "cs_resid": (2, 2, ()),
    "pca_resid": (1, 1, ()),
    "mat_peer": (1, 1, ()),
    "mat_up": (1, 1, ()),
    "mat_dn": (1, 1, ()),
    "mat_diff_peer": (1, 1, ()),
    "cs_rank": (1, 1, ()),
    "cs_zscore": (1, 1, ()),
    "cs_demean": (1, 1, ()),
    "sign": (1, 1, ()),
    "log1p_abs": (1, 1, ()),
    "clip_z": (1, 1, ()),
    "pow_sign": (1, 2, (1,)),
    "where": (3, 3, ()),
}


def build_primitive_table(graph_ctx: Optional[GraphContext] = None) -> Dict[str, Callable]:
    """Return a dict mapping all 27 primitive names to causal callables."""
    tbl: Dict[str, Callable] = {
        "min": np.minimum,
        "max": np.maximum,
        "sqrt": lambda x: np.sqrt(np.maximum(0.0, np.asarray(x, dtype=np.float64))),
        "abs": np.abs,
        "clip01": lambda x: np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0),
        "ts_diff": op_ts_diff,
        "ts_accel": op_ts_accel,
        "ts_ema": op_ts_ema,
        "ts_std": op_ts_std,
        "ts_zscore": op_ts_zscore,
        "ts_rank": op_ts_rank,
        "ts_corr": op_ts_corr,
        "ts_beta": op_ts_beta,
        "cs_resid": op_cs_resid,
        "pca_resid": op_pca_resid,
        "cs_rank": op_cs_rank,
        "cs_zscore": op_cs_zscore,
        "cs_demean": op_cs_demean,
        "sign": op_sign,
        "log1p_abs": op_log1p_abs,
        "clip_z": op_clip_z,
        "pow_sign": op_pow_sign,
        "where": op_where,
    }
    tbl.update(make_graph_ops(graph_ctx))
    return tbl
