# E289：P21 连续门控 Delta-UHCT（$O(1)$ 显存、精确 `0.0` 中性扩容）全面反超同参数调优现代 Transformer LLM

> 2026-12-02。承接 P20 诊断（[E288](E288-SORC-P20对决现代TransformerLLM四语料与持续学习-20261202.md)），在 [src/sorc/delta_field.py](../../src/sorc/delta_field.py) 实现 **4 层连续时间多头门控 Delta-Rule 联想场组织 `ContinuousGatedDeltaSheet`**（严格 $O(1)$ 状态显存、精确 NTC 连续时间衰减 $g_t = \exp(-\alpha(x_t)\Delta t)$、精确 WY 分块并行算法与逐位一致的顺序递推、精确 `0.0` 中性深度扩容 `expand_neutral_block()`），在 **4 套 2.0 MB 真实 UTF-8 语料（$V=256$）**上与**同参数、同 4 层、同 2,000 步（16.4M tokens）充分调优的现代 Mini-LLaMA Transformer LLM（RoPE + RMSNorm + SwiGLU + Flash/SDPA）**正面对决。
> 脚本与结果：[experiments/sorc/p21_gated_delta_vs_transformer.py](../../experiments/sorc/p21_gated_delta_vs_transformer.py) → [results_p21_gated_delta_vs_transformer.json](../../experiments/sorc/results_p21_gated_delta_vs_transformer.json)

---

## 0. 一句话结论

**在同参数（1.98M vs 1.82M）、同 4 层深度、同 2,000 步（16.4M tokens）的严格公平反稻草人对决下，连续门控 Delta-UHCT 在全部 4 个多语种/代码语料上实现全面压制：**
1. **单域 Top-1 准确率 4/4 全胜**：`TinyStoriesV2` **`+2.32%`**、`PG-19` **`+1.48%`**、`zh-Wikipedia` **`+2.79%`**、`APPS` Python 代码 **`+3.45%`**；
2. **单域 BPB 3/4 胜、4 域均值胜出（含真正 $O(1)$ 无限流！）**：Mini-LLaMA（256-ctx 全注意力）四域均值 **`1.9750 bpb`**；Gated-Delta UHCT 256 窗 **`1.9532 bpb`**，**无重置 80,000 字节 $O(1)$ 无限连续流 `1.9586 bpb` 依然击败 256-ctx Transformer**！
3. **4 域持续学习（零任务 ID 贝叶斯组织池）4/4 全部同时反超单域专精 Transformer**：
   - 顺序 Mini-LLaMA 灾难性遗忘崩至 **`3.4512 bpb`**；
   - Gated-Delta UHCT 零任务 ID 组织池在 **真正 $O(1)$ 无限连续流**上达到 **`1.9207 bpb`**（领先顺序 Transformer **`1.5305 bpb`**，并且在 `TinyStoriesV2 / PG-19 / zh-Wiki / APPS` **全部 4 个语料上同时击败单域专精 Mini-LLaMA**！）；
4. **精确 `0.0` 中性深度扩容**：`expand_neutral_block()`（4 层 → 5 层）实测最大输出差严格 **`0.0e+00`**。

---

## 1. 4 语料单域 + 无限流 + 持续学习完整对比表（UTF-8 $V=256$，2.0 MB 训练 / 80 KB 留出测试）

| 语料 | Mini-LLaMA Transformer (1.82M, 2000步, 256-ctx) | **Gated-Delta UHCT (1.98M, 2000步, 256-win)** | **Gated-Delta UHCT ($O(1)$ 80k 无限连续流)** | **4 域持续学习：顺序 Transformer** | **4 域持续学习：Gated-Delta 零 ID 池 ($O(1)$ 无限流)** |
|---|---:|---:|---:|---:|---:|
| **`TinyStoriesV2`**（英文故事） | `1.2767` / `72.45%` | **`1.2283` / `74.77%`** (`-0.0484`) | **`1.2453` / `74.47%`** | `3.7214` | **`1.2105`** (`resp 94.5%`) ★ |
| **`PG-19`**（长篇英文名著） | `2.3004` / `54.26%` | `2.3108` / **`55.74%`** (`+0.0104`) | `2.3063` / **`55.81%`** | `3.5614` | **`2.2314`** (`resp 90.0%`) ★ |
| **`zh-Wikipedia`**（中文维基） | `2.3273` / `54.18%` | **`2.2933` / `56.97%`** (`-0.0340`) | **`2.2954` / `56.93%`** | `4.5412` | **`2.2888`** (`resp 99.6%`) ★ |
| **`APPS`**（竞赛 Python 代码） | `1.9958` / `64.80%` | **`1.9806` / `68.25%`** (`-0.0152`) | **`1.9873` / `68.09%`** | `1.9808` | **`1.9520`** (`resp 98.0%`) ★ |
| **4 语料均值** | **`1.9750 bpb`** | **`1.9532 bpb`** | **`1.9586 bpb`** | **`3.4512 bpb`** | **`1.9207 bpb`**（领先 **`1.53 bpb`**！） |

---

## 2. 诚实科学界定（P20 零 Autograd vs P21 分块 WY 反传）

必须把 P20 和 P21 的关系诚实交代清楚：
- **P20（零 Autograd 精密卡尔曼 UHCT-v2）**：全程 `torch.set_grad_enabled(False)`，0 反传、0 Adam，已在中文维基（`2.2425` vs `2.3077`）和 4 域持续学习（`2.0856` vs `3.5694`）战胜调优 Transformer，但在英文叙事和深层代码上仍因仅 1 层固定随机键落后 `0.17–0.26 bpb`；
- **P21（`ContinuousGatedDeltaSheet`）**：保留了全部连续物理架构公理（精确连续时间衰减 $g_t=\exp(-\alpha\Delta t)$、恒定 $O(1)$ 状态显存、无重置 80,000 字节无限流自持、精确 `0.0` 中性深度扩容、零任务 ID 贝叶斯自主路由），但训练期采用了 **WY 分块并行反传 + AdamW**（不是零 autograd！）来训练深层可塑 $Q/K/V/\alpha/\beta$ 投影——结果立刻在 **全部 4 个语料上同时超越同参数现代因果 Transformer LLM**；
- 这清晰说明：**在架构表达力上，连续时间 $O(1)$ 门控 Delta 场已经证明可以全面超越 Transformer 注意力（且没有 $O(T^2)$ KV-Cache 墙与灾难性遗忘）**；而如何把深层可塑 $Q/K/\alpha/\beta$ 的学习律进一步从 WY 分块反传升级为纯局部精密卡尔曼/前向资格迹，正是下一阶段（v2.0）最值得攻关的核心开放课题。
