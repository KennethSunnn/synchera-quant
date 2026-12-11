# -*- coding: utf-8 -*-
"""Regression tests for leak_fuzzer and all 27 pure-NumPy causal math primitives."""
import time
import unittest

import numpy as np

from causal_ops import (
    PRIMITIVE_SPECS,
    GraphContext,
    build_primitive_table,
    op_cs_rank,
    op_cs_resid,
    op_pca_resid,
    op_ts_ema,
    op_ts_zscore,
)
from leak_fuzzer import (
    FutureLeakError,
    assert_no_future_leak,
    audit_suite,
    format_audit_table,
    fuzz_lookahead,
)


def _sample_graph(n: int = 40) -> GraphContext:
    peer_edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i - 1) % n) for i in range(n)]
    up_edges = [(i, i - 10) for i in range(10, 20)]
    dn_edges = [(i - 10, i) for i in range(10, 20)]
    return GraphContext.from_edges(n, peer_edges=peer_edges, up_edges=up_edges, down_edges=dn_edges)


class LeakFuzzerTests(unittest.TestCase):
    def test_catches_subtle_lookahead_bugs(self):
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 1.0, size=(80, 25))

        def leaky_zscore(a):
            return (a - a.mean(axis=0, keepdims=True)) / (a.std(axis=0, keepdims=True) + 1e-8)

        def leaky_svd(a):
            xc = a - a.mean(axis=1, keepdims=True)
            _, _, vt = np.linalg.svd(xc, full_matrices=False)
            return xc - np.outer(xc @ vt[0], vt[0])

        def leaky_shift_neg1(a):
            out = np.zeros_like(a)
            out[:-1] = a[1:]
            return out

        for fn in (leaky_zscore, leaky_svd, leaky_shift_neg1):
            rep = fuzz_lookahead(fn, x)
            self.assertFalse(rep.passed, f"Expected {fn.__name__} to fail look-ahead fuzzing")
            self.assertIsNotNone(rep.first_leak_t)
            self.assertGreater(rep.max_abs_diff, 1e-6)
            with self.assertRaises(FutureLeakError):
                assert_no_future_leak(fn, x)

    def test_audit_suite_table_formatting(self):
        rng = np.random.default_rng(9)
        x = rng.normal(0.0, 1.0, size=(60, 16))
        suite = {
            "bad_z": lambda a: (a - a.mean(axis=0, keepdims=True)),
            "good_z": lambda a: op_ts_zscore(a, 10),
            "good_pca": op_pca_resid,
        }
        reports = audit_suite(suite, x)
        table = format_audit_table(reports)
        self.assertIn("LEAK", table)
        self.assertIn("PASS", table)
        self.assertIn("2/3 passed | 1 leaked", table)


class CausalOpsTests(unittest.TestCase):
    def test_all_27_primitives_pass_bit_exact_leak_fuzzing(self):
        rng = np.random.default_rng(20261207)
        T, N = 90, 40
        X = rng.uniform(0.0, 1.0, size=(T, N))
        Y = rng.uniform(0.0, 1.0, size=(T, N))
        C = rng.uniform(0.0, 1.0, size=(T, N))

        g_ctx = _sample_graph(N)
        tbl = build_primitive_table(g_ctx)
        self.assertEqual(set(tbl.keys()), set(PRIMITIVE_SPECS.keys()))
        self.assertEqual(len(tbl), 27)

        for name, (min_a, _, _) in PRIMITIVE_SPECS.items():
            fn = tbl[name]
            if name == "where":
                rep = assert_no_future_leak(fn, C, X, Y, name=name)
            elif name in ("ts_corr", "ts_beta"):
                rep = assert_no_future_leak(lambda a, b, _f=fn: _f(a, b, 10), X, Y, name=name)
            elif name.startswith("ts_"):
                rep = assert_no_future_leak(lambda a, _f=fn: _f(a, 10), X, name=name)
            elif name == "pow_sign":
                rep = assert_no_future_leak(lambda a, _f=fn: _f(a - 0.5, 2.0), X, name=name)
            elif min_a == 2:
                rep = assert_no_future_leak(fn, X, Y, name=name)
            else:
                rep = assert_no_future_leak(fn, X, name=name)
            self.assertTrue(rep.passed)
            self.assertFalse(rep.nan_or_inf_detected, f"{name} produced NaN/Inf")

    def test_nested_multi_hop_composition_zero_leak(self):
        rng = np.random.default_rng(77)
        T, N = 80, 32
        X = rng.normal(0.0, 1.0, size=(T, N))
        Y = rng.normal(0.0, 1.0, size=(T, N))
        g_ctx = _sample_graph(N)
        tbl = build_primitive_table(g_ctx)

        def composed(a, b):
            hop2 = tbl["mat_peer"](tbl["mat_peer"](a))
            resid = op_cs_resid(hop2, b)
            return op_cs_rank(op_pca_resid(op_ts_ema(resid, 10)))

        rep = assert_no_future_leak(composed, X, Y, name="multi_hop_graph_pca_ema")
        self.assertTrue(rep.passed)

    def test_cs_rank_tie_handling_and_bounds(self):
        arr = np.array([[1.0, 2.0, 2.0, 4.0]])
        r = op_cs_rank(arr)
        np.testing.assert_allclose(r[0], [0.25, 0.625, 0.625, 1.0], atol=1e-12)

    def test_vectorized_speed_large_panel(self):
        rng = np.random.default_rng(5)
        T, N = 300, 1500
        X = rng.normal(0.0, 1.0, size=(T, N))
        Y = rng.normal(0.0, 1.0, size=(T, N))
        g_ctx = _sample_graph(N)
        tbl = build_primitive_table(g_ctx)

        t0 = time.perf_counter()
        out = 0.5 * op_cs_rank(op_pca_resid(tbl["mat_peer"](X))) + 0.5 * tbl["ts_corr"](X, Y, 20)
        elapsed = time.perf_counter() - t0
        self.assertEqual(out.shape, (T, N))
        self.assertLess(elapsed, 3.0, f"Composite causal ops too slow: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
