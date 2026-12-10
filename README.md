<div align="center">

<img src="./assets/og-card.png" alt="SynchEra — Cross-Market Quantitative Screening & Forward Research" width="760" />

# SynchEra · 衍相

**Free, no-login cross-market quantitative screening & tamper-evident forward research across China A-Shares, US Equities, and Hong Kong Stocks.**

[Live Platform (EN)](https://www.synchera.cn/?lang=en) · [中文入口](https://www.synchera.cn/?lang=zh) · [Global Market Pulse](https://www.synchera.cn/pulse?lang=en) · [Sector Heatmap](https://www.synchera.cn/heatmap?lang=en) · [Forward Alphas](https://www.synchera.cn/alphas?lang=en)

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(Stdlib)-informational.svg)](#tamper-evident-forward-ledger-verifier)

</div>

---

## Why SynchEra?

Most retail stock tools show price charts and opaque scores. Most quantitative backtests suffer from look-ahead bias, survivorship bias, or quiet post-hoc edits when live performance turns ugly.

**SynchEra** explores a more transparent approach to public quantitative research:

1. **Gate-by-Gate Stock Inspection** — Search any covered stock across China A-Shares (5,300+), US Equities (5,500+), and core Hong Kong equities to see which objective fundamental, liquidity, and risk-control gates it passes or fails.
   - Try direct examples: [NVDA](https://www.synchera.cn/stock/us/NVDA?lang=en) · [AAPL](https://www.synchera.cn/stock/us/AAPL?lang=en) · [600519.SH (Moutai)](https://www.synchera.cn/stock/cn/600519.SH) · [00700 (Tencent)](https://www.synchera.cn/stock/hk/00700)
2. **Global Market Pulse & Regime Thermometer** — Track cross-market risk appetite (equities, rates, gold, crude, FX) and see whether the current regime favors trend, range rotation, or defense: [Open Pulse](https://www.synchera.cn/pulse?lang=en).
3. **Cross-Market Sector Heatmap** — Visualize daily sector leadership and turnover distribution across CN, US, and HK markets: [Open Heatmap](https://www.synchera.cn/heatmap?lang=en).
4. **Tamper-Evident Forward Tracking** — Models graduate through a strict three-stage anti-leakage pipeline (*Development → Sealed Out-of-Sample Blind Box → Forward Paper Ledger*) and are tracked forward daily with SHA-256 hash chaining: [View Forward Alphas](https://www.synchera.cn/alphas?lang=en).

---

## What Is Open-Sourced Here?

This repository hosts the public documentation and a **zero-dependency SHA-256 hash-chain forward ledger verifier** (`ledger_verifier/`), designed for any quantitative researcher who wants provable, append-only forward performance records that cannot be silently altered after the fact.

> **Scope note:** Proprietary signal formulas, internal execution adapters, and private portfolio configurations are intentionally kept private. This repository contains only open methodology and standalone verification tooling.

### Core Idea: Hash-Chained Forward Ledgers

Each daily record in a JSONL forward ledger binds:
- `prev_hash`: the SHA-256 digest of the previous trading day's record (`"GENESIS"` for day 1),
- `body`: canonicalized (`sort_keys=True`) JSON payload containing date, strategy/book NAV, daily return, and metadata,
- `hash`: `SHA-256(prev_hash + canonical_json(body))`.

If a single digit of any historical return, date, or position count is modified later—or if an unfavorable day is deleted or reordered—the entire downstream hash chain breaks immediately.

---

## Tamper-Evident Forward Ledger Verifier

Requires **Python 3.9+** and **zero third-party packages**.

### 1. Verify the included sample ledger

```bash
python -m ledger_verifier verify examples/sample_forward_ledger.jsonl
```

Expected output:

```text
[OK] Verified 5 records | genesis -> 2026-12-08 | tip=<sha256...>
```

### 2. Append a new trading day to your own ledger

```bash
python -m ledger_verifier append my_ledger.jsonl \
  --date 2026-12-10 \
  --nav 1.0245 \
  --daily-return 0.0082 \
  --regime trend \
  --note "forward session close"
```

### 3. Simulate tampering and watch detection catch it

```bash
python -m ledger_verifier tamper-demo examples/sample_forward_ledger.jsonl
```

### 4. Run tests

```bash
python -m unittest discover -s tests -v
```

---

## Design Principles

- **Point-in-Time Discipline**: Historical analysis avoids future financial filings and uses adjusted price series consistently.
- **Hard Guardrails Separated from Signals**: Risk filters (liquidity, corporate distress flags, drawdown brakes) are isolated from alpha ranking logic.
- **Privacy & Compliance First**: The public web portal operates behind a read-only isolated gateway with no user accounts required.

---

## Disclaimer

SynchEra and all tools in this repository are provided strictly for **public quantitative research, educational demonstration, and technical verification**. Nothing on [www.synchera.cn](https://www.synchera.cn/?lang=en) or in this repository constitutes investment advice, solicitation, or a recommendation to buy or sell any security. Markets involve risk; make all financial decisions independently.

---

## License

Released under the [MIT License](./LICENSE).
