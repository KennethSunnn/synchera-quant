<div align="center">

<img src="./assets/og-card.png" alt="衍相 · SynchEra — 跨市场量化审股与前向研究展示" width="760" />

# 衍相 · SynchEra

**免费、免登录的跨市场量化审股与防篡改前向研究平台（覆盖 A 股 · 美股 · 港股）**

[打开网站（中文）](https://www.synchera.cn/?lang=zh) · [Live Site (EN)](https://www.synchera.cn/?lang=en) · [全球盘面脉冲](https://www.synchera.cn/pulse) · [板块热力图](https://www.synchera.cn/heatmap) · [Alpha 前向追踪](https://www.synchera.cn/alphas)

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![零依赖](https://img.shields.io/badge/依赖-零第三方包%20(纯标准库)-informational.svg)](#防篡改前向账本验证工具)

</div>

---

## 为什么做衍相（SynchEra）？

市面上的看盘工具大多只展示行情和黑箱评分，而量化领域的历史回测又极易陷入未来函数、过拟合，甚至在实盘走差后悄悄修改历史记录的困境。

**衍相（SynchEra）** 尝试用更透明的方式做公开量化研究展示：

1. **逐关审股与风控体检**：覆盖 5,300+ 沪深 A 股、5,500+ 美股及港股核心标的，免费免登录输入任意代码，直接查看它在客观财报指标、流动性与风控护栏上的通过或拦截状态。
   - 直达示例：[贵州茅台 (600519.SH)](https://www.synchera.cn/stock/cn/600519.SH) · [宁德时代 (300750.SZ)](https://www.synchera.cn/stock/cn/300750.SZ) · [NVIDIA (NVDA)](https://www.synchera.cn/stock/us/NVDA?lang=en) · [腾讯控股 (00700)](https://www.synchera.cn/stock/hk/00700)
2. **全球盘面脉冲与市场气候温度计**：汇总跨市场核心股指、美债、黄金、原油与汇率脉冲信号，直观观察当日大盘处于趋势、震荡还是防守状态：[查看全球盘面](https://www.synchera.cn/pulse)。
3. **跨市场板块热力图**：一屏对比 A 股、美股、港股当日行业强弱与成交分布：[查看热力图](https://www.synchera.cn/heatmap)。
4. **防篡改前向透明追踪**：研究模型须经过「开发箱 → 密封样本外盲考 → 每日防篡改前向模拟追踪」三阶段筛选，前向净值按日写入 SHA-256 哈希链：[查看 Alpha 追踪](https://www.synchera.cn/alphas)。

---

## 本仓库开源了什么？

本仓库提供项目的公开方法论说明，以及一套**纯 Python 标准库、零第三方依赖的 SHA-256 防篡改前向账本验证工具**（`ledger_verifier/`）。任何量化开发者都可以用它为自己的策略建立不可事后篡改的前向实验记录，并对外提供一键验真能力。

> **开源边界说明**：策略因子配方、组合优化参数与内部执行接口保持闭源；本仓库仅包含公开方法论与独立验真工具。

### 核心原理：SHA-256 哈希链前向账本

每日追加写入 JSONL 账本的记录包含三部分：
- `prev_hash`：上一交易日记录的 SHA-256 摘要（首日为 `"GENESIS"`）；
- `body`：按字段名排序规范化后的当日净值、收益率、市场状态与备注；
- `hash`：`SHA-256(prev_hash + canonical_json(body))`。

只要有人事后篡改历史上任意一天的收益率、删除亏损日或调换日期顺序，后续整条哈希链的校验都会立刻报错并精确定位到被改动行号。

---

## 防篡改前向账本验证工具

仅需 **Python 3.9+**，**零外部依赖**。

### 1. 校验内置示例账本

```bash
python -m ledger_verifier verify examples/sample_forward_ledger.jsonl
```

正常输出示例：

```text
[OK] Verified 5 records | genesis -> 2026-12-08 | tip=<sha256...>
```

### 2. 追加记录到你自己的前向账本

```bash
python -m ledger_verifier append my_ledger.jsonl \
  --date 2026-12-10 \
  --nav 1.0245 \
  --daily-return 0.0082 \
  --regime trend \
  --note "forward session close"
```

### 3. 一键演示“事后篡改抓包”

```bash
python -m ledger_verifier tamper-demo examples/sample_forward_ledger.jsonl
```

### 4. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 免责声明

衍相（[www.synchera.cn](https://www.synchera.cn/)）及本仓库提供的全部代码与数据展示仅供**公开量化研究演示、学术交流与技术验真**使用，不构成对任何上市公司的事实认定、信用评价或证券投资建议。市场有风险，任何决策请独立审慎判断。

---

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
