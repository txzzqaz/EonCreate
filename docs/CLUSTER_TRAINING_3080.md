# EonCreate 共享集群（TORQUE/PBS · node02 RTX 3080 Ti 12 GB）部署与运行记录

> 2026-12-02。严格按照 `/home/qazokmwsxijn/Documents/26ks/集群使用手册.md` 与 `集群部署记录.md` 落地迁移：**TORQUE 6.1（`qsub`/`#PBS`）**、显式指定 `node02`（RTX 3080 Ti 12 GB，驱动 `570.172.08` 匹配 `torch 2.8.0+cu128`）、必须带 `#PBS -j oe` + `#PBS -k oe`、内部墙钟自停（`MAX_SECONDS=41400 < 12h` 绝不触发 `qdel` 导致节点 down）。

---

## 1. 全集群可用 GPU 实测普查（2026-12-02）

| 节点 | 硬件配置 | 当前状态 | 分配角色 |
|---|---|---|---|
| `node01` | 登录节点（64 核 + 1× RTX 3080 Ti） | `offline`（严禁跑计算） | 仅传文件、`qsub`、监控 |
| **`node02`** | 64 核 + **RTX 3080 Ti 12 GB** (`cu128`) | **空闲 → 已启用** | **`1833.node01`：`Emergent-50M` 全域全能模型（304M tokens）** |
| `node03` | 64 核 + RTX 3080 Ti 12 GB | 已被他人占用（`8.27/12 GB, 65%`） | **礼貌避让，绝不抢卡** |
| **`node04`** | 64 核 + **RTX 3080 Ti 12 GB** (`cu128`) | **空闲 → 已启用** | **`1841.node01`：`Emergent-50M-ZH` 中文教育专精组织（78M 中文 tokens）** |
| `node05/06` | 36 核纯 CPU 节点 | 无 GPU | — |
| `node07/08` | 112 核节点 | `down` | — |
| **`node09`** | 80 核 + **NVIDIA RTX PRO 4500 Blackwell 32 GB** (`cc 12.0`, 驱动 `620.73`) | **100% 空闲 → 已启用！** | **`1840.node01`：`Emergent-150M`（`139.4M` 参数，64 个同质单元，全 304M 语料！）** |

*(为什么不跨节点做传统同步 DDP，而采用 **EonCreate 原生异步分域 + 大参数并行**？本集群无 InfiniBand 互联、且 `node09` 与 `node02/04` 算力异构；用 32 GB Blackwell 跑 `139.4M` 旗舰全能体、两张 3080 Ti 跑 `50M` 全能体与 `50M` 中文专精组织，**3 张空闲 GPU 100% 满载零通信等待**，训练完成后可直接通过 EonCreate 零任务 ID 贝叶斯组织池无缝协同！)*

---

## 2. 正在运行的 3 路集群训练作业

1. **`1833.node01`（`node02` RTX 3080 Ti 12 GB）**：`Emergent-50M`（`48.8M` 参数，32 单元），已过编译稳跑 **`23,434 tok/s`**（`CE: 9.84 → 6.87`），目标 25,000 步（`307.2M` tokens），日志 `/home/jiangyihan/eoncreate/eon50m_n02.o1833`；
2. **`1840.node01`（`node09` RTX PRO 4500 Blackwell 32 GB）**：**`Emergent-150M`（`139.4M` 参数，16 层 × 4 = 64 个全同质单元，恒定 `3.0 MB` $O(1)$ 状态显存）**，免梯度检查点全速 `--compile`，目标 25,000 步（`204.8M` tokens），日志 `/home/jiangyihan/eon150m_n09.o1840`；
3. **`1841.node01`（`node04` RTX 3080 Ti 12 GB）**：`Emergent-50M-ZH` 中文专精组织（`48.8M` 参数，专吃 `zh_fineweb_edu` 78M 中文教育 tokens），日志 `/home/jiangyihan/eoncreate/eon50m_n04.o1841`。

所有作业均内置 `MAX_SECONDS=41400`（11.5h < 12h 墙钟自动优雅存盘自停），绝不触发 `qdel`。

---

## 3. 一键监控与结果回收命令

```bash
# 查看全部 3 路作业状态与最新进度
ssh cluster 'qstat -u jiangyihan; echo "--- n02 (50M) ---"; tail -n 5 /home/jiangyihan/eoncreate/eon50m_n02.o1833; echo "--- n09 (139M Blackwell) ---"; tail -n 5 /home/jiangyihan/eon150m_n09.o1840; echo "--- n04 (50M-ZH) ---"; tail -n 5 /home/jiangyihan/eoncreate/eon50m_n04.o1841'

# 回收全部 3 路权重与评测 JSON 到本机
rsync -a --partial --info=stats2 cluster:/home/jiangyihan/eoncreate/runs/ ./runs_cluster/
```

## 4. 第二轮进阶模式（已合入 `scripts/train_eoncreate_cluster.py`）

1. **周期性自扩展/自裁剪呼吸（`--evolve-every 5000`）**：
   每 5,000 步执行一次 Strict-A 拓扑呼吸——自动裁剪 `ema_activation < 0.05` 的休眠单元；若 CE 收敛放缓，对最高负载层执行精确 `0.0` `mitosis_unit`（分裂过载单元）或 `birth_unit`（中性生新单元），断点自动保存异构 `units_per_layer` 以便 `--resume` 无损恢复。
   ```bash
   qsub -N eon50m_evolve -l nodes=node02:ppn=8,mem=32gb,walltime=12:00:00 \
     -v PRESET=50m,STEPS=25000,BATCH_SIZE=12,GRAD_ACCUM=2,EXTRA_ARGS="--compile --resume --evolve-every 5000 --prune-thresh 0.05" \
     scripts/submit_eoncreate_pbs.pbs
   ```
2. **三节点 NFS 异步 DiLoCo 合训同 1 个模型（零 NCCL / 容忍异构卡与高延迟）**：
   三台节点（`node02 + node04 + node09`）各自独立狂飙 `500` 步，每 500 步把伪梯度原子写入共享 NFS 目录做 Nesterov 外层加权合并，把 3 张异构卡真正合成 1 个统一模型：
   ```bash
   SYNC=/home/jiangyihan/eoncreate/sync_50m_3node
   qsub -N diloco_n02 -l nodes=node02:ppn=8,mem=32gb,walltime=12:00:00 -v PRESET=50m,STEPS=20000,BATCH_SIZE=12,GRAD_ACCUM=2,EXTRA_ARGS="--compile --diloco-sync-dir $SYNC --diloco-every 500 --diloco-workers 3 --diloco-worker-id n02" scripts/submit_eoncreate_pbs.pbs
   qsub -N diloco_n04 -l nodes=node04:ppn=8,mem=32gb,walltime=12:00:00 -v PRESET=50m,STEPS=20000,BATCH_SIZE=12,GRAD_ACCUM=2,EXTRA_ARGS="--compile --diloco-sync-dir $SYNC --diloco-every 500 --diloco-workers 3 --diloco-worker-id n04" scripts/submit_eoncreate_pbs.pbs
   qsub -N diloco_n09 -l nodes=node09:ppn=12,mem=48gb,walltime=12:00:00 -v PRESET=50m,STEPS=20000,BATCH_SIZE=16,GRAD_ACCUM=2,EXTRA_ARGS="--compile --diloco-sync-dir $SYNC --diloco-every 500 --diloco-workers 3 --diloco-worker-id n09" scripts/submit_eoncreate_pbs.pbs
   ```

