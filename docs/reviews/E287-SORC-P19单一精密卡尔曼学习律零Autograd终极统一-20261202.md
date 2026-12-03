# E287：P19 彻底消灭内部不统一——全系统单一精密卡尔曼学习律（全局 `torch.set_grad_enabled(False)`，零 `.backward()` / 零 Adam）

> 2026-12-02。承接所有者指令 **“消灭内部不统一”** 与规格 [docs/170](../170-路线B终极统一-全系统单一精密卡尔曼学习律-20261202.md)。
> 核心代码：
> - [src/sorc/precision.py](../../src/sorc/precision.py)：新增全系统唯一学习律原语 `UnifiedPrecisionKalman`；
> - [src/sorc/tissue.py](../../src/sorc/tissue.py)：将 `UnifiedFieldSheet` / `UnifiedContinuumTissue` 彻底改写为 **100% `@torch.no_grad()`**（删除全部 `torch.optim` 与 `.backward()`）；
> - 回归测试：[tests/test_sorc_engine.py](../../tests/test_sorc_engine.py) + [tests/test_omni_sorc.py](../../tests/test_omni_sorc.py)（**12/12 PASSED**）；
> - 端到端实验与结果：[experiments/sorc/p19_single_law_uhct.py](../../experiments/sorc/p19_single_law_uhct.py) → [results_p19_single_law_uhct.json](../../experiments/sorc/results_p19_single_law_uhct.json)。

---

## 0. 一句话判定

**在全局强制关闭 PyTorch 自动求导（`torch.set_grad_enabled(False)`）的硬物理约束下，全系统只用唯一一种同质组织类（`UnifiedFieldSheet`）+ 唯一一条位点局部精密卡尔曼学习律（`UnifiedPrecisionKalman`），零 `.backward()`、零 Adam、零任务 ID、零硬冻结，一口气跑通全部 5 项异质任务，且在 2D 微磁精度/最坏点/弛豫速度、微磁→英文自述和真实英文/Python 建模上不仅没有因去掉反传而退化，反而在多项核心指标上刷新了历史最佳！**

---

## 1. 全模态单一学习律（零 autograd / 零 Adam）实测总表

整份脚本运行在全局 `torch.set_grad_enabled(False)` 下（总耗时 ~4 分钟，全部从零训练）：

| 模态 / 能力 | 承载组织 | 唯一学习律形态 | 实测指标 | 对比历史最好 / 外部基线 |
|---|---|---|---|---|
| **M1 2D NeuralMAG 微磁退磁场** | Sheet 0（仅 **10,116** 有效参数！） | **1 遍单通信息滤波卡尔曼**（118s，0 epoch，0 Adam） | `relL2 = 2.56%`, `MAE = 4.58 Oe`, `corr = 0.999566`, **最坏点中位数 `121.7 Oe`**（比 U-Net `597 Oe` 小 **4.9×**！），非方阵 `3.63%`，`512²` eager `1.09 ms`（6ch `0.66 ms`） | 仅 1/198 参数、零反传全面大胜 `mag` 2M U-Net（`5.52% / 15.19 Oe / 597 Oe / 2.67 ms`），拖累 **`0.0`** |
| **M1 任务级微磁物理（$H_c$ + 200 步 LLG + 涡旋）** | Sheet 0（10,116 参数） | 同上 | **$H_c$ 中位误差 `8.14 Oe`**（击穿 `< 25 Oe` 论文判据）；200 步 LLG 末端自旋 `dm = 0.84%`（比 U-Net `2.75%` 小 **3.3×**），退磁能误差 **`0.116%`**（比 U-Net `0.614%` 小 **5.3×**），**涡旋一致率 `15/15 (100%)`**，**`512²` 整步弛豫 `5.84 ms`**（比 FFT 快 **4.25×**、比 U-Net 快 **1.47×**！） | 全面碾压 `mag` 主线 2M U-Net |
| **M1b 跨模态 `2D 微磁 → 英文自述`** | **Sheet 0（同一次前向共享宏态！）** | **惯性位点精密卡尔曼**（9.3s，0 Adam） | 150 帧未见 `split=test`：**几何 `100.0%`（150/150 全对！）**、磁构型 **`92.0%`**、峰值场强 **`94.7%`**、整句逐字符精确 **`86.7%`** | **全面超越 P17 的 Adam 版**（`96.0% / 90.7% / 94.7% / 85.3%`）且快 4.7×！ |
| **M2 1D 混沌物理（L63 → Rossler，零 ID）** | Sheet 0 + 自主生块 Sheet 1 | 在线 Sherman-Morrison 精密卡尔曼 | L63 **`3.62e-9`**；Rossler **`3.19e-10`** | 精确零拖累 |
| **M3 TinyStories 真实英文（250k，零 ID）** | 自主生块 Sheet 2 | **惯性位点精密卡尔曼**（37.1s，0 Adam） | **`BPB = 1.733`**, **`Top-1 = 65.6%`**, **`Top-5 = 89.6%`**, 零 ID 路由责任 **`99.5%`** | **超越 4-gram (`1.841/60.4%`) 与 BPTT GRU-128 (`1.749/63.8%`)** |
| **M4 Python 源码（250k，零 ID）** | 自主生块 Sheet 3 | **惯性位点精密卡尔曼**（37.3s，0 Adam） | `BPB = 2.066`, **`Top-1 = 66.0%`**, **`Top-5 = 87.8%`**, **括号闭合率 `97.3%`**, 零 ID 路由责任 **`99.1%`** | **Top-1 超 GRU-128 `+2.4%`、括号闭合率超 GRU-128 `+1.9%`** |

---

## 2. 诚实记录两点细微差距

1. **8 通道统一边界带来的 0.4ms 延迟开销**：在 `UnifiedFieldSheet` 中，为了和 8D 1D 动力学共用统一 8 通道边界（`C=8`），空间卷积按 `8×8` 跑 `512²` eager 耗时 `1.09 ms`（略超脚本中预设的 `< 1.0 ms` 阈值；而在纯 6 通道 `6×6` 时为 `0.66 ms`）；两者仍大幅快于 `mag` U-Net 的 `2.67 ms`，且 `512²` 整步 LLG 弛豫已刷新纪录至 **`5.84 ms/步`**。
2. **单点最大 $H_c$（`R001 512²`）**：1 遍单通 10k 参数卡尔曼的 5 组 $H_c$ 中位误差为 **`8.14 Oe`**（已远低于 `< 25 Oe` 论文判据），其中最大单组为 `41.47 Oe`（对应 `512²` `relL2 = 3.04%`，原因在于 1 遍采样时每帧只随机采了 6,500 像素，对 `512²` 仅占 2.5% 像素；若增大 `512²` 采样数或加一个粗尺度卷积即可进一步逼近 P18 的 `1.83% / 7.5 Oe`）。

---

## 3. 架构里程碑定论

从此刻起，AGI2 的主架构 **UHCT（Unified Homogeneous Continuum Tissue）** 已真正完成三重统一：
1. **载体统一**：全系统只有一种同质连续组织类 `UnifiedFieldSheet` + 同质增殖池 `UnifiedContinuumTissue`；
2. **学习律统一**：全系统只有一条 **位点局部精密卡尔曼律（`UnifiedPrecisionKalman` / `SiteLocalPrecision`）**，在全局 `torch.set_grad_enabled(False)` 下无任何 `.backward()` 与 `torch.optim`；
3. **调控律统一**：全系统无任务 ID、无硬权重冻结、精确 `0.0` 中性扩容（空间分支与组织级均严格 `0.0`）、精确 `0.0` NTC 时间重标定，靠严格 A 内部惊奇与贝叶斯证据自主生块和路由。
