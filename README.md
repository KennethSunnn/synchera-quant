<div align="center">

<img src="./assets/preview-alphas.png" alt="SynchEra — Blind-Vault Alpha Pipeline & Forward Tracking" width="820" />

# SynchEra Quant · 衍相

**Anti-lookahead fuzzing, 27 pure-NumPy causal quant math primitives (including online Oja PCA & sparse graph ops), and zero-dependency SHA-256 tamper-evident forward ledger verification.**

[Live Platform (EN)](https://www.synchera.cn/?lang=en) · [中文入口](https://www.synchera.cn/?lang=zh) · [Global Pulse & AI Power Meter](https://www.synchera.cn/pulse?lang=en) · [Forward Alphas](https://www.synchera.cn/alphas?lang=en) · [Stock Inspection (NVDA)](https://www.synchera.cn/stock/us/NVDA?lang=en)

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![CI](https://github.com/KennethSunnn/synchera-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/KennethSunnn/synchera-quant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pure NumPy / Stdlib](https://img.shields.io/badge/Core-Stdlib%20%2B%20Pure%20NumPy-informational.svg)](#whats-inside)

</div>

---

## The Problem This Solves

Most quantitative backtests fail in live trading for two boring, preventable reasons:

1. **Subtle look-ahead leakage** — full-sample Z-scores, full-period SVD/PCA neutralization, or centered rolling windows quietly leak future information into day `t`.
2. **Silent post-hoc drift** — when a forward paper track record turns ugly, historical rows get "re-exported" or dropped.

**`synchera-quant`** gives you three lightweight, drop-in engineering guardrails extracted from our live cross-market research platform ([www.synchera.cn](https://www.synchera.cn/?lang=en))—without dragging in heavy backtesting frameworks.

---

## What's Inside

| Module | Dependencies | What It Does |
|---|---|---|
| [`leak_fuzzer/`](./leak_fuzzer/) | NumPy | **Bit-exact look-ahead bias fuzzer.** Mutates future rows (`t > t_cut`) across multiple cut points with extreme shocks and asserts `output[:t_cut + 1]` is bit-identical (`atol=1e-12`). Plugs straight into `pytest`. |
| [`causal_ops/`](./causal_ops/) | Pure NumPy *(no pandas)* | **27 causal-by-construction math primitives**: O(1) prefix-sum rolling calculus (`ts_diff`, `ts_accel`, `ts_corr`, `ts_beta`), **online causal Oja PCA** (`pca_resid`, replacing leaky full-period SVD), sparse graph propagation (`mat_peer`, `mat_up`, `mat_dn`, `mat_diff_peer`), and cross-sectional ops. |
| [`ledger_verifier/`](./ledger_verifier/) | **Zero (Stdlib only)** | **SHA-256 hash-chained forward ledger verifier.** Append-only JSONL performance records where modifying, deleting, or reordering a single past day breaks the chain immediately. |

> **Scope note:** Proprietary alpha formulas, private market datasets, and internal execution adapters stay private. Everything in this repo is standalone, general-purpose verification and causal math tooling you can use in your own quant stack.

---

## 30-Second Quickstart

```bash
git clone https://github.com/KennethSunnn/synchera-quant.git
cd synchera-quant
pip install -e ".[math]"      # installs numpy only (ledger_verifier needs nothing)
```

### 1. Catch Subtle Look-Ahead Bugs in One Line (`leak_fuzzer`)

Run the built-in benchmark comparing 3 classic leaky implementations against their causal replacements:

```bash
python examples/catch_subtle_leaks.py
```

Output:

```text
=== Bit-Exact Look-Ahead Bias Audit ===
STATUS   FACTOR                       FIRST_LEAK_T   MAX_DRIFT
-----------------------------------------------------------------
LEAK     buggy_full_sample_zscore     0              4.65e+00
LEAK     buggy_full_period_svd_pca    0              3.53e-02
LEAK     buggy_centered_rolling       30             1.64e+01
PASS     causal_ts_zscore(20)         -              0.00e+00
PASS     causal_oja_pca_resid         -              0.00e+00
PASS     causal_ts_ema(20)            -              0.00e+00
PASS     causal_cs_zscore             -              0.00e+00
-----------------------------------------------------------------
Summary: 4/7 passed | 3 leaked
```

Drop it directly into your `pytest` CI pipeline to guard any factor or ML feature pipeline:

```python
import numpy as np
from leak_fuzzer import assert_no_future_leak
from causal_ops import op_pca_resid, op_ts_ema, op_cs_rank

def my_alpha(panel: np.ndarray) -> np.ndarray:
    # Online causal Oja PCA + causal EMA + daily cross-sectional rank
    return op_cs_rank(op_pca_resid(op_ts_ema(panel, 20)))

rng = np.random.default_rng(42)
assert_no_future_leak(my_alpha, rng.normal(size=(120, 50)))  # raises FutureLeakError if drift > 1e-12
```

### 2. Sparse Graph Propagation & Causal Math Primitives (`causal_ops`)

Model sector peers, supply-chain spillover, or upstream/downstream squeeze cleanly with **zero pandas dependency** and **zero look-ahead**:

```python
import numpy as np
from causal_ops import GraphContext, build_primitive_table

# Directed (target, source) edges for N assets
graph = GraphContext.from_edges(
    n_nodes=40,
    peer_edges=[(i, (i + 1) % 40) for i in range(40)],
    up_edges=[(10, 0), (11, 1)],  # downstream <- upstream
)
ops = build_primitive_table(graph)

X = np.random.default_rng(0).normal(size=(250, 40))
# 2-hop peer diffusion residualized against online causal market factor
signal = ops["cs_rank"](ops["pca_resid"](ops["mat_peer"](ops["mat_peer"](X))))
```

All 27 primitives included:
- **Time-series calculus (8)**: `ts_diff`, `ts_accel`, `ts_ema`, `ts_std`, `ts_zscore`, `ts_rank`, `ts_corr`, `ts_beta`
- **Linear algebra, Online PCA & Graph ops (6)**: `cs_resid`, `pca_resid` (Oja online PCA), `mat_peer`, `mat_up`, `mat_dn`, `mat_diff_peer`
- **Cross-sectional & Gating (13)**: `cs_rank`, `cs_zscore`, `cs_demean`, `sign`, `log1p_abs`, `clip_z`, `pow_sign`, `where`, `min`, `max`, `sqrt`, `abs`, `clip01`

### 3. Verify a Tamper-Evident Forward Ledger (`ledger_verifier`, Zero Dependencies)

Each daily JSONL record binds `hash = SHA-256(prev_hash + canonical_json(body))`:

```bash
# Verify the included sample ledger (pure stdlib, no pip install required)
python -m ledger_verifier verify examples/sample_forward_ledger.jsonl
# -> [OK] Verified 5 records | 2026-12-02 -> 2026-12-08 | mdd=0.52% | tip=5facc382470929ae...

# Append a new trading day to your own forward ledger
python -m ledger_verifier append my_ledger.jsonl --date 2026-12-11 --nav 1.0142 --ret 0.0038
```

---

## Live Public Research Platform: SynchEra

These guardrails power our free, no-login public quantitative research station at **[www.synchera.cn](https://www.synchera.cn/?lang=en)** covering **China A-Shares (5,300+)**, **US Equities (5,500+)**, and **Core Hong Kong Equities**:

<table>
  <tr>
    <td width="50%">
      <a href="https://www.synchera.cn/pulse?lang=en">
        <img src="./assets/preview-pulse.png" alt="Global Market Pulse & US AI Data Center Power Meter" />
      </a>
      <br />
      <strong>Global Market Pulse & U.S. AI Data Center Power Meter</strong> — Cross-asset regime thermometer (37 live macro/equity feeds) + regional US grid load tracking (PJM, ERCOT, SOCO vs US48).
    </td>
    <td width="50%">
      <a href="https://www.synchera.cn/stock/us/NVDA?lang=en">
        <img src="./assets/preview-stock.png" alt="Cross-Market Stock Inspection Terminal" />
      </a>
      <br />
      <strong>Cross-Market Stock Inspection</strong> — Intraday VWAP, chip cost distribution, short pressure, insider/13F consensus, and objective risk gates across CN / US / HK. Try <a href="https://www.synchera.cn/stock/us/NVDA?lang=en">NVDA</a> · <a href="https://www.synchera.cn/stock/cn/600519.SH">600519.SH</a> · <a href="https://www.synchera.cn/stock/hk/00700">00700</a>.
    </td>
  </tr>
</table>

---

## Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## Disclaimer

This repository and [www.synchera.cn](https://www.synchera.cn/?lang=en) are provided strictly for quantitative research, software verification, and educational purposes. Nothing herein constitutes investment advice, a recommendation, or a solicitation to buy or sell any security.

## License

MIT License — see [LICENSE](./LICENSE).
