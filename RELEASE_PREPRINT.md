# 抢优先权发布手册（Priority release runbook）

**唯一目标：在最短时间内产出一个带 DOI、带时间戳、陌生人能复现的公开记录。**
不是"做完项目"，不是"最优论文"，是**可引用的时间戳 + 能站住的三张表**。

判定标准（三条同时成立才算发布完成）：

- [ ] 预印本有 DOI 且公开可访问
- [ ] 仓库可 `git clone` + 一条命令跑出 `16 passed`
- [ ] 三张 headline 表是多 seed（或明确标注 single-run）

---

## 0. 现在只差 4 个机械动作（预计 40 分钟）

```bash
# 1) 填身份（6 个文件里的占位符）
python scripts/set_identity.py \
  --name "你的名字" --email "you@example.com" --github "你的GitHub用户名" \
  --affiliation "学校/单位（没有就写 Independent Researcher）" \
  --orcid "有就填，没有删掉 --orcid"
python scripts/set_identity.py --name ... # 先 --dry-run 看一眼

# 2) 提交许可与元数据（显式 add，别把在跑的 P27 半成品带进 preprint 快照）
git add LICENSE NOTICE TRADEMARK.md CONTRIBUTING.md THIRD_PARTY_NOTICES.md \
        DATA_AND_MODELS.md CITATION.cff .zenodo.json pyproject.toml \
        CHRONOLOGY.md RELEASE_PREPRINT.md docs/LICENSE README.md .gitignore \
        scripts/set_identity.py scripts/add_seed_control.py scripts/gen_chronology.sh \
        experiments/sorc/p21_gated_delta_vs_transformer.py \
        experiments/sorc/p22_organic_distributed_uhct.py \
        experiments/sorc/p23_real_language_interactive.py \
        experiments/sorc/p24_self_expansion_and_convergence.py \
        experiments/sorc/p26_eoncreate_living_topology.py
git commit -m "chore(release): Apache-2.0 code / CC BY 4.0 docs / provenance + citation metadata"
# 之后单独提交 P27 相关（它属于 v2 或第二篇）

# 3) 建远程并推
git remote add origin git@github.com:<账号>/eoncreate.git
git branch -M main && git push -u origin main

# 4) 打 tag + Zenodo DOI（GitHub → Settings → Integrations → Zenodo → 打开仓库 → 发 release）
git tag -a v0.1.0-preprint -m "preprint snapshot for priority claim"
git push origin v0.1.0-preprint
```

Zenodo 会返回形如 `10.5281/zenodo.XXXXXX` 的 DOI。把它贴进 `README.md` 顶部、
`CITATION.cff` 的 `identifiers:`、以及论文的 Data/Code Availability 段落。

> `.zenodo.json` 已经写好（title/描述/关键词/许可）。GitHub release 页面里的
> 元数据会被它覆盖，所以不用在网页上重填。

---

## 1. 三张表必须多 seed（预计 2–3 小时，可后台跑）

当前的 `results_p*.json` 是**单次运行**（`meta` 里没有 seed 字段，`wall_s` 是单跑时长）。
审稿人和面试官的第一句话就是"几个 seed"。这一项是**性价比最高的可信度投资**。

脚本已打上 `SORC_SEED` 开关（`scripts/add_seed_control.py`，已 apply + 编译通过）：

```bash
cd /home/qazokmwsxijn/Documents/AGI2
export PYTHONPATH=src
for s in 0 1 2; do
  SORC_SEED=$s P24_OUT=experiments/sorc/results_p24_seed$s.json python experiments/sorc/p24_self_expansion_and_convergence.py
  SORC_SEED=$s P26_OUT=experiments/sorc/results_p26_seed$s.json python experiments/sorc/p26_eoncreate_living_topology.py
done
```

预计 GPU 时间（单次实测）：P24 `97 s`、P26 `171 s`、P21 `894 s`。
→ 3 seed 全覆盖 ≈ **55 分钟**；只做 P24 + P26 ≈ **13 分钟**。

**注意 GPU 争用**：这些实验与 P27 蒸馏共用同一张 8 GB 卡。P27 在跑时直接
`CUDA out of memory`（已实测）。等 P27 结束，或 `CUDA_VISIBLE_DEVICES=` 用 CPU 跑
（P24/P26 在 CPU 上大约 10–20× 慢，不推荐）。

数据侧故意保持固定 seed（`gen_lorenz63(seed=0)` 等），只变初始化——这样复现
隔离的是"初始化敏感性"，论证更强。若要连数据一起变，手工改对应 `seed=` 字面量。

汇总写法（表格里每个格子写 `mean ± std (n=3)`，并在 caption 注明 n）：

| 结果 | 原来（单跑） | 3-seed 后写 |
|---|---|---|
| P24 自扩展→聚结 | `1→3→1` 块，`7.68×` 压缩 | `1→3→1` 在 `3/3` seed 复现 |
| P26 分裂分化 | Python `82.8%` / 中文 `73.6%` | `mean±std`，并报"分化方向是否一致" |
| P21 4 语料 | `1.9207 bpb` | `mean±std`，附配对差值 |

如果时间实在不够：**至少给 P26（分裂/中性，最反直觉）和 P24（聚结，最容易被
质疑"事后挑的"）**，并在正文明确写"其余为单次运行，代码与随机种子固定可复现"。
**主动写清单跑，比被审稿人抓出来强 10 倍。**

---

## 2. 预印本落地：不要卡在 arXiv endorsement

arXiv 新作者在 cs.LG 提交**大概率需要 endorsement**（要一个在该分区有足够
投稿记录的背书人）。这会拖 1–4 周，而你正处在抢时间戳的阶段。

**先拿时间戳，再等 arXiv：**

| 渠道 | 时长 | 有 DOI | 备注 |
|---|---|---|---|
| **ChinaXiv**（中科院预印本） | 数小时–2 天 | ✅ | 中文界面、国内可访问、审核轻；对保研材料也认 |
| **OSF Preprints** | 即时 | ✅ | 最省事，国际可见，无背书门槛 |
| **TechRxiv**（IEEE） | 1–3 天 | ✅ | 工程向，格式要求宽松 |
| **Zenodo**（软件/整仓） | 即时 | ✅ | 已经在第 0 步拿到；这是**代码**的时间戳 |
| arXiv cs.LG | 1–4 周（含背书） | — | 声望最高，用来做最终版 |

**推荐顺序（同一天完成前两项）：**

1. 当天：Zenodo 软件 DOI + OSF（或 ChinaXiv）论文 DOI → **时间戳已锁定**
2. 7 天内：arXiv 提交（背书同步在找）
3. arXiv 上线后：所有 DOI 互相 cross-reference（`related_identifiers`）

Markdown → PDF：

```bash
pandoc docs/paper/SORC_UHCT_Paper_Draft_v1.md \
  -o docs/paper/SORC_UHCT_Paper_Draft_v1.pdf \
  --pdf-engine=xelatex -V CJKmainfont="Noto Sans CJK SC" \
  -V geometry:margin=2.5cm --number-sections
```

（论文正文是英文，只有少量中文引用；没有 xelatex 就先用
`--pdf-engine=wkhtmltopdf` 或直接提交 GitHub 上的 Markdown 链接 + PDF。）

---

## 3. 论文的 3 处最小改动（别重写，只补防弹衣）

1. **摘要加一句 scope**：所有"击败 Transformer"的结论都建立在
   `~2M 参数 × 2 MB 切片 × 256 ctx` 上。现在摘要里写了规模，但读起来仍像普遍结论。
   加一句："All Transformer comparisons are matched-parameter at the ~2M scale on
   2 MB corpus slices; see §4 for scaling boundaries." 这一句能让面试官从
   "这人在吹"切换到"这人知道自己边界在哪"。
2. **§4 局限补一条**：single-run / 无外部独立复现（做了 3 seed 就改成
   "3 seeds, single machine, no external replication"）。
3. **把最强、最不可争议的结果前置**：`43.8k 参数、630 帧从零训练，在官方
   150 帧测试集上打赢 1.27M 参数、140k 帧预训练的 U-Net` —— 这是全篇唯一
   "外部基准 + 官方划分 + 参数量差 29×"的结果，最抗打。摘要第 3 段应是它，
   而不是 24 语料终身学习（后者只有你一家在做，无法对标，说服力弱）。

---

## 4. 三个目标各自真正需要什么

| 目标 | 真正起作用的东西 | 现在缺的 |
|---|---|---|
| **保研** | 一作 + DOI + 一封推荐人邮件 + 能当面讲清 3 分钟 | 推荐人（见下） |
| **进 AI 公司** | 能 30 分钟讲透 trilemma（无 autograd / 无 task ID / `0.0` 扩容）+ 现场跑 demo | `scripts/chat_uhct.py` 的 checkpoint 需要单独 release |
| **赞助/孵化** | 一页 "what I need"（算力 + 时间，不是融资 PPT）+ 一个可验证里程碑 | 明确要多少钱、买到什么数 |

**推荐人怎么找（24 小时内可做）**：给 2–3 位做 continuous-time / SSM / 长上下文
的老师发 5 行邮件：一句话结论 + 论文链接 + 仓库链接 + 一个具体问题（"§2.3 的
信息形式卡尔曼与 RLS 等价，这个论证是否够"）。**问具体问题**才会回；附上
"16/16 可复现"比任何形容词有用。

**公司在看什么**：`git log` 114 commits / 26 个阶段报告 / 379 份 review 文档
本身就是"能持续推进"的最强证据——比简历上的"熟悉 PyTorch"有用。把
`CHRONOLOGY.md` 放进 README 链接。

---

## 5. 现在**不要**做的事

- ❌ **等 P27 完成再发。** P27 是 Qwen 蒸馏，属于第二条产品线；它会把发布拖 1–2 周，
  而它不改变本文的任何 headline claim。P27 进 v2 或第二篇。
- ❌ **再优化许可。** Apache-2.0 + CC BY 4.0 已经是"10 分钟内能做完"的决定，已做完。
  继续在这里花时间对保研/公司/赞助的边际收益是 0。
- ❌ **把 15 GB `runs/`、7.4 GB `data/`、1.2 GB `models/` 传上去。** 已 gitignore；
  提交前 `git status --short | wc -l` 应为个位数。
- ❌ **在没做 3 seed 前把"击败 Transformer"放进标题。** 标题里的强声明必须有
  误差棒托底。
- ❌ **清理 `docs/` 里的内部判断。** "所有者否决了 X 线"、"诚实记录局限"这类记录
  是你**独立探索过程**的证明，对优先权和可信度是正资产，不要洗掉。

---

## 6. 发布后 72 小时清单

- [ ] README 顶部贴两个 DOI + `16/16` + 三条 headline 数字
- [ ] 发一条推/知乎/小红书：一张图（`43.8k vs 1.27M` 对比）+ 两个链接，别写长文
- [ ] 给 5 位可能引用的人发邮件（有具体问题的版本）
- [ ] 开 Issues 模板：`reproduction report`（让陌生人帮你做外部复现，这是最快建立
      可信度的方式）
- [ ] 把 arXiv 版和 OSF 版互相 `related_identifiers`
