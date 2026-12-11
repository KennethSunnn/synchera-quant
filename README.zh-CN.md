<div align="center">

<img src="./assets/preview-alphas.png" alt="SynchEra 衍相 — 密封锁箱 Alpha 流水线与前向追踪" width="820" />

# SynchEra Quant · 衍相

**逐比特未来函数抓鬼器（`leak_fuzzer`）· 27 个纯 NumPy 因果量化原语（含在线 Oja PCA 与稀疏图传导）· 零依赖 SHA-256 防篡改前向账本校验器。**

[中文在线站](https://www.synchera.cn/?lang=zh) · [English Site](https://www.synchera.cn/?lang=en) · [全球脉冲与美国AI算力电表](https://www.synchera.cn/pulse?lang=zh) · [前向 Alpha 追踪](https://www.synchera.cn/alphas?lang=zh) · [个股体检示例（茅台）](https://www.synchera.cn/stock/cn/600519.SH)

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![CI](https://github.com/KennethSunnn/synchera-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/KennethSunnn/synchera-quant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pure NumPy / Stdlib](https://img.shields.io/badge/Core-Stdlib%20%2B%20Pure%20NumPy-informational.svg)](#开源模块一览)

</div>

---

## 为什么做这个开源工具箱？

绝大多数回测夏普看着很漂亮、一上模拟盘/实盘就哑火的量化策略，往往死在两个工程细节上：

1. **隐蔽未来函数泄露**：全样本标准化（Z-score）、全时段 SVD/PCA 去共因、居中滑动窗口或无意中的负向位移，悄悄把未来信息塞进了第 `t` 天。
2. **事后静默改成绩**：前向跟踪一跑差，旧记录被重新导出覆盖或悄悄删掉。

**`synchera-quant`** 从我们的跨市场量化投研站 [www.synchera.cn](https://www.synchera.cn/?lang=zh) 中抽离出三套独立、轻量的工程护栏，不绑架你的回测框架，直接插进现有研究代码和 CI 就能用。

---

## 开源模块一览

| 模块 | 依赖 | 解决什么问题 |
|---|---|---|
| [`leak_fuzzer/`](./leak_fuzzer/) | NumPy | **逐比特未来函数抓鬼器。** 在多个时间切点对 `t > t_cut` 注入极端随机篡改，校验 `0..t_cut` 是否逐比特一致（`atol=1e-12`），1 行代码挂进 `pytest` 抓隐蔽穿越。 |
| [`causal_ops/`](./causal_ops/) | 纯 NumPy *（无 pandas）* | **27 个构造即因果（Causal-by-Construction）的数学原语**：O(1) 前缀和滚动微积分（一阶/二阶导、滚动相关/回归）、**Oja 在线因果 PCA**（替代会泄露未来的全时段 SVD）、通用稀疏关系图传导（同链/上下游 `mat_peer`/`mat_up`/`mat_dn`）与截面统计门控。 |
| [`ledger_verifier/`](./ledger_verifier/) | **零依赖（纯标准库）** | **SHA-256 哈希链防篡改前向账本校验器。** 每日追加记录绑定前一日哈希，任何事后篡改单日收益、删行或重排都会立刻断链报错。 |

> **边界说明**：私有因子公式、内部数据管线与执行模块不对外公开；本仓库仅包含通用、独立的防穿越测试、因果数学原语与哈希链校验工具。

---

## 30 秒上手

```bash
git clone https://github.com/KennethSunnn/synchera-quant.git
cd synchera-quant
pip install -e ".[math]"   # 仅需 numpy（单独用 ledger_verifier 甚至零依赖）
```

### 1. 一行代码抓出隐蔽未来函数（`leak_fuzzer`）

运行内置演示，现场对比 3 种常见“偷看未来”写法与对应因果实现：

```bash
python examples/catch_subtle_leaks.py
```

实跑输出：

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

直接放进你的 `pytest` 单元测试里守住每一条新因子：

```python
import numpy as np
from leak_fuzzer import assert_no_future_leak
from causal_ops import op_pca_resid, op_ts_ema, op_cs_rank

def my_alpha(panel: np.ndarray) -> np.ndarray:
    return op_cs_rank(op_pca_resid(op_ts_ema(panel, 20)))

rng = np.random.default_rng(42)
assert_no_future_leak(my_alpha, rng.normal(size=(120, 50)))  # 漂移 > 1e-12 立即抛 FutureLeakError
```

### 2. 稀疏图传导与 27 个纯 NumPy 因果原语（`causal_ops`）

不依赖 pandas，即可在全市场面板上做二级同链传导与在线因果去共因：

```python
import numpy as np
from causal_ops import GraphContext, build_primitive_table

graph = GraphContext.from_edges(
    n_nodes=40,
    peer_edges=[(i, (i + 1) % 40) for i in range(40)],
    up_edges=[(10, 0), (11, 1)],
)
ops = build_primitive_table(graph)

X = np.random.default_rng(0).normal(size=(250, 40))
signal = ops["cs_rank"](ops["pca_resid"](ops["mat_peer"](ops["mat_peer"](X))))
```

### 3. 零依赖 SHA-256 防篡改前向账本校验（`ledger_verifier`）

```bash
python -m ledger_verifier verify examples/sample_forward_ledger.jsonl
python -m ledger_verifier append my_ledger.jsonl --date 2026-12-11 --nav 1.0142 --ret 0.0038
```

---

## 在线公开研究站：SynchEra 衍相

免费、免登录的跨市场客观研究与透明前向追踪演示站：**[www.synchera.cn](https://www.synchera.cn/?lang=zh)**（覆盖 A 股 5,300+、美股 5,500+、港股核心标的）：

<table>
  <tr>
    <td width="50%">
      <a href="https://www.synchera.cn/pulse?lang=zh">
        <img src="./assets/preview-pulse.png" alt="全球市场脉冲与美国 AI 数据中心电网负荷温度计" />
      </a>
      <br />
      <strong>全球市场脉冲 & 美国 AI 算力电表</strong> — 跨市场风险偏好温度计 + 美国 AI 数据中心核心电网（PJM / ERCOT / SOCO）实际电力负荷跟踪。
    </td>
    <td width="50%">
      <a href="https://www.synchera.cn/stock/us/NVDA?lang=en">
        <img src="./assets/preview-stock.png" alt="跨市场个股客观体检终端" />
      </a>
      <br />
      <strong>跨市场个股客观体检</strong> — 筹码分布、卖空压力、机构持仓与客观风控排雷门禁。示例：<a href="https://www.synchera.cn/stock/cn/600519.SH">贵州茅台</a> · <a href="https://www.synchera.cn/stock/us/NVDA?lang=en">NVDA</a> · <a href="https://www.synchera.cn/stock/hk/00700">腾讯控股</a>。
    </td>
  </tr>
</table>

---

## 免责声明

本仓库及 [www.synchera.cn](https://www.synchera.cn/?lang=zh) 仅用于量化工程验证、方法论研究与教育演示，不构成任何投资建议、收益承诺或证券买卖招揽。投资有风险，决策须谨慎。

## License

MIT License — 详见 [LICENSE](./LICENSE)。
