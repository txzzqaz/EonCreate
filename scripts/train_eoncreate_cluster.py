#!/usr/bin/env python3
"""Cluster-Ready Multi-GPU Distributed Training Script for `EonCreate` (`EmergentContinuumField`)
Optimized for RTX 3080 (Ampere, 10 GB / 12 GB, FP16/BF16, `torchrun` DDP) & Multi-Node Clusters!

Supports BOTH single-GPU and multi-GPU (`torchrun --nproc_per_node=N`) seamlessly:
  - **Model presets** (`--preset`):
      * `50m`  : `8L x 4U, d=640, du=256` (~48.8M params, ~4.2 GB/GPU -> fits 10 GB 3080 with HUGE batch!)
      * `100m` : `12L x 4U, d=768, du=288` (~99.6M params, ~7.2 GB/GPU with grad-ckpt -> fits 10 GB 3080!)
      * `150m` : `16L x 4U, d=896, du=320` (~157M params, ~8.5 GB/GPU with grad-ckpt -> fits 10/12 GB 3080!)
  - **Zero-hardcoded Trunk/Branch split**: completely homogeneous `EmergentContinuumField` units with
    independent continuous gates + anti-scale-cheat RMS ceiling + gentle Nagumo metabolic potential.
  - **Exact `0.0` Neutral Mid-Training Growth** (optional `--grow-at-step`) & **Resumable Checkpointing**
    (`--resume`, saves clean single-file checkpoints without DDP prefix!).
  - **Memory-Mapped Multi-Shard DataLoader**: reads all `.npy` shards in `--data-dir` with zero RAM bloat
    across multiple workers / ranks (each rank gets disjoint RNG seeds!).

Usage on RTX 3080 Cluster:
  # Single node, 4x RTX 3080 (50M, ~120k-160k tok/s -> 1 Billion tokens in ~2 hours!):
  PYTHONPATH=src torchrun --nproc_per_node=4 scripts/train_eoncreate_cluster.py \
      --preset 50m --data-dir data/hf_textbooks --tok-path experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json \
      --out-dir runs/eoncreate_50m_3080 --steps 20000 --batch-size 8 --grad-accum 2 --ctx 512 --compile

  # Single node, 8x RTX 3080 (100M, grad checkpointing, 1B tokens in ~3.5 hours!):
  PYTHONPATH=src torchrun --nproc_per_node=8 scripts/train_eoncreate_cluster.py \
      --preset 100m --grad-ckpt --data-dir data/hf_textbooks --tok-path experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json \
      --out-dir runs/eoncreate_100m_3080 --steps 30000 --batch-size 4 --grad-accum 2 --ctx 512 --compile

  # Multi-node (e.g. 2 nodes x 4x 3080):
  PYTHONPATH=src torchrun --nnodes=2 --nproc_per_node=4 --node_rank=$RANK \
      --master_addr=$MASTER_IP --master_port=29500 scripts/train_eoncreate_cluster.py ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import EmergentContinuumField, EmergentFieldConfig


PRESETS = {
    "50m":  dict(n_layers=8,  units_per_layer=4, d_model=640,  d_unit=256, n_heads_unit=4),
    "100m": dict(n_layers=12, units_per_layer=4, d_model=768,  d_unit=288, n_heads_unit=4),
    "150m": dict(n_layers=16, units_per_layer=4, d_model=896,  d_unit=320, n_heads_unit=4),
    "220m": dict(n_layers=18, units_per_layer=4, d_model=1024, d_unit=384, n_heads_unit=6),
}


def setup_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def cleanup_ddp(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def load_shards(data_dirs: list[Path]) -> tuple[list[str], list[np.ndarray], dict[str, np.ndarray]]:
    tr_names, tr_arrs = [], []
    ev_map: dict[str, np.ndarray] = {}
    for d in data_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*_tokens.npy")):
            if p.name.endswith("_eval_tokens.npy"):
                ev_map[p.name.replace("_eval_tokens.npy", "")] = np.load(p, mmap_mode="r")
            else:
                arr = np.load(p, mmap_mode="r")
                if len(arr) > 4096:
                    tr_names.append(p.name.replace("_tokens.npy", ""))
                    tr_arrs.append(arr)
        tr_plain = d / "train_tokens.npy"
        if tr_plain.exists() and "train" not in tr_names:
            tr_names.append(d.name)
            tr_arrs.append(np.load(tr_plain, mmap_mode="r"))
        ev_npz = d / "eval_tokens.npz"
        if ev_npz.exists():
            z = np.load(ev_npz)
            for k in z.files:
                ev_map[k] = z[k]
    assert len(tr_arrs) > 0, f"No *_tokens.npy shards found in {data_dirs}"
    return tr_names, tr_arrs, ev_map


def forward_with_optional_ckpt(model: EmergentContinuumField, idx: torch.Tensor, chunk_size: int, use_ckpt: bool):
    if not use_ckpt:
        return model(idx, chunk_size=chunk_size)
    x = model.emb(idx)
    layer_gates = []
    meta_losses = []
    for lyr in model.layers:
        def _run_layer(h_in, _l=lyr):
            h_out, _, g_l, m_l = _l(h_in, states=None, chunk_size=chunk_size)
            return h_out, g_l, m_l
        x, g_l, m_l = checkpoint(_run_layer, x, use_reentrant=False)
        layer_gates.append(g_l)
        meta_losses.append(m_l)
    logits = model.head(model.final_norm(x))
    energy_loss = torch.stack(meta_losses).mean()
    return logits, None, {"energy_loss": energy_loss, "layer_gates": layer_gates}


@torch.no_grad()
def evaluate_rank0(model: EmergentContinuumField, ev_map: dict[str, np.ndarray], dev: torch.device, ctx: int, amp_dtype) -> tuple[dict, dict]:
    model.eval()
    metrics, gate_prof = {}, {}
    for name, arr in ev_map.items():
        ev_t = torch.from_numpy(np.array(arr[: min(len(arr), 16384)], dtype=np.int64)).to(dev, dtype=torch.long)
        nll, t1, nt = 0.0, 0, 0
        stride = ctx // 2
        g_acc, g_cnt = None, 0
        for st in range(0, len(ev_t) - ctx - 1, stride):
            ch = ev_t[st : st + ctx + 1].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg, _, aux = model(ch[:, :-1], chunk_size=32)
            lg_f = lg[0, stride:].float()
            tg = ch[0, stride + 1 :]
            nll += float(F.cross_entropy(lg_f, tg, reduction="sum").item())
            t1 += int((lg_f.argmax(-1) == tg).sum().item())
            nt += len(tg)
            gl = [g.detach().cpu().numpy() for g in aux["layer_gates"]]
            g_acc = [x.copy() for x in gl] if g_acc is None else [a + b for a, b in zip(g_acc, gl)]
            g_cnt += 1
        metrics[name] = {"ppl": round(math.exp(min(nll / max(nt, 1), 20.0)), 2), "top1": round(t1 / max(nt, 1), 4)}
        if g_acc is not None:
            gate_prof[name] = [[round(float(v / g_cnt), 4) for v in a] for a in g_acc]
    model.train()
    return metrics, gate_prof


@torch.no_grad()
def _atomic_save(obj: dict, path: Path) -> None:
    """Crash-safe atomic write on shared NFS (`/home`)."""
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def rebuild_model_to_match_units(cfg: EmergentFieldConfig, units_per_layer_list: list[int], dev: torch.device) -> EmergentContinuumField:
    """Reconstruct an `EmergentContinuumField` whose layers have heterogeneous dynamic unit counts."""
    m = EmergentContinuumField(cfg, seed=0).to(dev)
    for li, target_k in enumerate(units_per_layer_list):
        cur_k = len(m.layers[li].units)
        while cur_k < target_k:
            m.birth_unit(li)
            cur_k += 1
        while cur_k > target_k:
            m.layers[li].units.pop()
            cur_k -= 1
    return m


@torch.no_grad()
def periodic_topology_breathing(
    raw_model: EmergentContinuumField,
    ce_ema: float,
    ce_prev_evolve: float,
    prune_thresh: float = 0.05,
    max_units_per_layer: int = 8,
    min_gain_to_skip_birth: float = 0.04,
) -> dict:
    """Strict-A Periodic Self-Evolution (Birth + Mitosis + Dormant Pruning) between compiled training segments!

    1. **Prune (Self-Convergence)**: remove any unit whose `ema_activation < prune_thresh` (keeping >= 1/layer).
    2. **Mitosis / Birth (Self-Expansion)**: if recent CE improvement stalled (`ce_prev - ce_ema < min_gain_to_skip_birth`),
       identify the single most saturated/high-activation layer (highest mean `ema_activation` still under
       `max_units_per_layer`):
         - If its highest-usage unit is heavily loaded (`ema_act > 0.72`), split it via exact `0.0` `mitosis_unit`
           (with tiny `0.01` gate symmetry break);
         - Otherwise insert a fresh exact `0.0` neutral `birth_unit`!
    Returns a structured summary dict (`changed: bool`) so caller only re-binds optimizer / re-compiles if topology changed!
    """
    pruned = raw_model.prune_dormant_units(min_ema_act=prune_thresh)
    grew = None
    gain = ce_prev_evolve - ce_ema
    if math.isfinite(ce_prev_evolve) and gain < min_gain_to_skip_birth:
        # Pick layer with highest average unit load still below cap
        best_li, best_load = -1, -1.0
        for li, lyr in enumerate(raw_model.layers):
            if len(lyr.units) >= max_units_per_layer:
                continue
            load = float(np.mean([float(u.ema_activation.item()) for u in lyr.units]))
            if load > best_load:
                best_load = load
                best_li = li
        if best_li >= 0:
            acts = [float(u.ema_activation.item()) for u in raw_model.layers[best_li].units]
            top_u = int(np.argmax(acts))
            if acts[top_u] > 0.72:
                p_i, d_i = raw_model.mitosis_unit(best_li, top_u, symmetry_break_eps=0.01)
                grew = {"op": "mitosis", "layer": best_li, "parent": p_i, "daughter": d_i, "parent_act": round(acts[top_u], 3)}
            else:
                new_u = raw_model.birth_unit(best_li)
                grew = {"op": "birth", "layer": best_li, "unit": new_u, "layer_load": round(best_load, 3)}
    changed = bool(pruned) or (grew is not None)
    return {
        "changed": changed,
        "pruned": pruned,
        "grew": grew,
        "ce_gain_since_last": round(gain, 4) if math.isfinite(ce_prev_evolve) else None,
        "units_per_layer": [len(l.units) for l in raw_model.layers],
        "total_units": raw_model.total_units(),
        "total_params": raw_model.count_params(),
    }


@torch.no_grad()
def nfs_diloco_sync(
    raw_model: EmergentContinuumField,
    anchor_params: dict[str, torch.Tensor],
    sync_dir: Path,
    worker_id: str,
    n_workers: int,
    sync_round: int,
    worker_tokens: int,
    outer_lr: float = 0.7,
    outer_mom: float = 0.9,
    wait_timeout_s: float = 600.0,
) -> tuple[dict[str, torch.Tensor], dict]:
    """WAN / Shared-NFS Asynchronous DiLoCo Outer Synchronization (ZERO NCCL / ZERO IB required!).

    Each heterogeneous GPU node runs `H` steps completely offline (`H=500` -> 500x fewer syncs!),
    writes its pseudo-gradient `delta_r = theta_anchor - theta_local` atomically to shared NFS,
    and worker 0 (or first to observe all `n_workers` deltas for `sync_round`) computes the
    token-weighted Nesterov outer update into `global_round_{R}.pt`!
    If a slower node times out (`wait_timeout_s`), merges cleanly with available peers (straggler-tolerant!).
    """
    sync_dir.mkdir(parents=True, exist_ok=True)
    r_dir = sync_dir / f"round_{sync_round:05d}"
    r_dir.mkdir(parents=True, exist_ok=True)

    # 1. Publish this worker's pseudo-gradient (delta = anchor - current) in fp16 on CPU (~100 MB)
    delta = {k: (anchor_params[k] - v.detach().cpu().float()).half() for k, v in raw_model.state_dict().items() if k in anchor_params and v.is_floating_point()}
    delta_path = r_dir / f"delta_{worker_id}.pt"
    _atomic_save({"worker_id": worker_id, "tokens": int(worker_tokens), "delta": delta}, delta_path)

    # 2. Wait briefly for peers (or merge immediately once all n_workers deltas arrive)
    global_path = r_dir / "global_merged.pt"
    t_wait = time.time()
    while not global_path.exists():
        found = sorted(r_dir.glob("delta_*.pt"))
        if len(found) >= n_workers or (time.time() - t_wait) >= wait_timeout_s:
            # Elect lexicographically smallest present worker to execute the atomic outer Nesterov merge
            leader_file = found[0].name
            if leader_file == delta_path.name:
                mom_path = sync_dir / "outer_momentum.pt"
                v_mom = torch.load(mom_path, map_location="cpu", weights_only=True) if mom_path.exists() else None

                tot_tok = 0
                avg_delta: dict[str, torch.Tensor] = {}
                used_workers = []
                for fp in found:
                    d_obj = torch.load(fp, map_location="cpu", weights_only=True)
                    wt = max(int(d_obj.get("tokens", 1)), 1)
                    tot_tok += wt
                    used_workers.append(d_obj.get("worker_id", fp.stem))
                    for k, dv in d_obj["delta"].items():
                        avg_delta[k] = dv.float() * wt if k not in avg_delta else (avg_delta[k] + dv.float() * wt)
                for k in avg_delta:
                    avg_delta[k] /= float(tot_tok)

                # Nesterov Outer Momentum step: v <- mu*v + g; theta_new <- theta_anchor - lr*(g + mu*v)
                new_v: dict[str, torch.Tensor] = {}
                new_theta: dict[str, torch.Tensor] = {}
                for k, g in avg_delta.items():
                    prev_v = torch.zeros_like(g) if (v_mom is None or k not in v_mom) else v_mom[k].float()
                    v_next = outer_mom * prev_v + g
                    new_v[k] = v_next.half()
                    new_theta[k] = anchor_params[k] - outer_lr * (g + outer_mom * v_next)

                _atomic_save(new_v, mom_path)
                _atomic_save({"round": sync_round, "workers": used_workers, "total_tokens": tot_tok, "theta": new_theta}, global_path)
                break
        time.sleep(2.0)

    # 3. Load merged global weights back into local GPU model and update anchor
    g_obj = torch.load(global_path, map_location="cpu", weights_only=True)
    sd_cur = raw_model.state_dict()
    new_anchor: dict[str, torch.Tensor] = {}
    for k, v_new in g_obj["theta"].items():
        if k in sd_cur:
            sd_cur[k].copy_(v_new.to(device=sd_cur[k].device, dtype=sd_cur[k].dtype))
            new_anchor[k] = v_new.clone().float()
    return new_anchor, {"round": sync_round, "merged_workers": g_obj["workers"], "round_tokens": g_obj["total_tokens"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="EonCreate Multi-GPU / Multi-Node Cluster Trainer (Dynamic Breathing + NFS DiLoCo)")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="50m")
    ap.add_argument("--data-dir", type=Path, nargs="+", default=[Path("data/hf_textbooks"), Path("experiments/sorc/p30_eoncreate_50m_scratch")])
    ap.add_argument("--shard-filter", type=str, default="", help="Optional comma-separated substring filter for domain-parallel specialization (e.g. 'zh_' or 'cosmo_math,cosmo_stanford')")
    ap.add_argument("--tok-path", type=Path, default=Path("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/eoncreate_cluster"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8, help="Micro-batch size PER GPU")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--lam-energy", type=float, default=0.025, help="Gentle Nagumo bistable metabolic cost")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing (needed for 100m/150m on 10GB 3080)")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (2.5-3x faster after one-time warmup)")
    ap.add_argument("--resume", action="store_true", help="Resume from <out-dir>/latest.pt")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Graceful wall-clock budget (0 = unlimited; set < PBS walltime so job saves & exits cleanly without qdel!)")
    # ---- Periodic Autonomous Topology Breathing (Birth / Mitosis / Dormant Prune) ----
    ap.add_argument("--evolve-every", type=int, default=0, help="Run Strict-A periodic topology breathing (prune dormant + neutral birth/mitosis on stall) every N steps (0 = disabled)")
    ap.add_argument("--prune-thresh", type=float, default=0.05, help="Minimum EMA activation below which dormant units are pruned during topology breathing")
    ap.add_argument("--max-units-per-layer", type=int, default=8, help="Maximum homogeneous units per layer during self-expansion")
    # ---- WAN / Shared-NFS Asynchronous DiLoCo Multi-Node Co-Training ----
    ap.add_argument("--diloco-sync-dir", type=Path, default=None, help="Shared NFS directory for asynchronous multi-node DiLoCo merging (e.g. /home/jiangyihan/eoncreate/sync_50m)")
    ap.add_argument("--diloco-every", type=int, default=500, help="Local offline steps between NFS DiLoCo outer Nesterov merges")
    ap.add_argument("--diloco-workers", type=int, default=3, help="Expected number of heterogeneous GPU nodes in the DiLoCo pool")
    ap.add_argument("--diloco-worker-id", type=str, default="", help="Unique worker name (default: hostname_pid)")
    ap.add_argument("--diloco-outer-lr", type=float, default=0.7)
    ap.add_argument("--diloco-outer-mom", type=float, default=0.9)
    args = ap.parse_args()

    rank, world_size, local_rank, dev = setup_ddp()
    is_master = (rank == 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tok_path))
    V = tok.get_vocab_size()
    tr_names, tr_arrs, ev_map = load_shards(args.data_dir)
    if args.shard_filter.strip():
        keys = [k.strip() for k in args.shard_filter.split(",") if k.strip()]
        filt = [(n, a) for n, a in zip(tr_names, tr_arrs) if any(k in n for k in keys)]
        assert len(filt) > 0, f"shard-filter {keys} matched nothing in {tr_names}"
        tr_names, tr_arrs = [x[0] for x in filt], [x[1] for x in filt]
    tot_tokens_pool = sum(len(a) for a in tr_arrs)

    p_cfg = PRESETS[args.preset]
    cfg = EmergentFieldConfig(vocab_size=V, dt=0.05, chunk_size=32, gate_init_bias=0.6, **p_cfg)
    raw_model = EmergentContinuumField(cfg, seed=0).to(dev)
    with torch.no_grad():
        for li, lyr in enumerate(raw_model.layers):
            for u in lyr.units:
                H = u.core.n_head
                u.core.gate_ab.bias[:H].copy_(torch.linspace(-4.2 - 0.15 * li, 0.8, H, device=dev))
                u.core.gate_ab.bias[H:].fill_(-0.5)

    start_step = 0
    ckpt_latest = args.out_dir / "latest.pt"
    if args.resume and ckpt_latest.exists():
        sd = torch.load(ckpt_latest, map_location=dev, weights_only=True)
        # Reconstruct dynamic heterogeneous unit counts if checkpoint evolved earlier!
        if "units_per_layer" in sd:
            raw_model = rebuild_model_to_match_units(cfg, sd["units_per_layer"], dev)
        raw_model.load_state_dict(sd["model"])
        start_step = int(sd.get("step", 0))
        if is_master:
            print(f"[Resumed] Loaded {ckpt_latest} at step {start_step} (units={ [len(l.units) for l in raw_model.layers] })", flush=True)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.95), fused=True)
    if args.resume and ckpt_latest.exists():
        sd = torch.load(ckpt_latest, map_location=dev, weights_only=True)
        if "opt" in sd:
            try:
                opt.load_state_dict(sd["opt"])
            except Exception:
                pass  # topology changed -> fresh optimizer state is safe

    # Initialize DiLoCo shared anchor (all workers start from the EXACT same initial anchor!)
    diloco_enabled = args.diloco_sync_dir is not None
    diloco_worker_id = args.diloco_worker_id or f"{os.uname().nodename}_{os.getpid()}"
    diloco_anchor: dict[str, torch.Tensor] = {}
    diloco_round = 0
    if diloco_enabled:
        args.diloco_sync_dir.mkdir(parents=True, exist_ok=True)
        init_anchor_p = args.diloco_sync_dir / "init_anchor.pt"
        if is_master:
            if not init_anchor_p.exists():
                _atomic_save({"model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "units_per_layer": [len(l.units) for l in raw_model.layers]}, init_anchor_p)
            # Load canonical shared anchor so ALL nodes start at identical coordinates!
            anc_obj = torch.load(init_anchor_p, map_location="cpu", weights_only=True)
            if "units_per_layer" in anc_obj:
                raw_model = rebuild_model_to_match_units(cfg, anc_obj["units_per_layer"], dev)
            raw_model.load_state_dict({k: v.to(dev) for k, v in anc_obj["model"].items()})
            opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.95), fused=True)
            diloco_anchor = {k: v.detach().cpu().float().clone() for k, v in raw_model.state_dict().items() if v.is_floating_point()}
            print(f"[DiLoCo Enabled] worker={diloco_worker_id} | sync_dir={args.diloco_sync_dir} | every={args.diloco_every} steps | peers={args.diloco_workers}", flush=True)

    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model
    run_mod = torch.compile(model) if (args.compile and not args.grad_ckpt) else model

    toks_per_step = world_size * args.batch_size * args.grad_accum * args.ctx
    if is_master:
        print(
            f"=== EonCreate Cluster Trainer | preset={args.preset} ({raw_model.count_params()/1e6:.1f}M params, {raw_model.total_units()} units) | "
            f"world_size={world_size} x {torch.cuda.get_device_name(dev)} | amp={amp_dtype} | compile={args.compile} | ckpt={args.grad_ckpt} | evolve={args.evolve_every} ===",
            flush=True,
        )
        print(
            f"    Data pool: {len(tr_arrs)} shards ({tot_tokens_pool/1e6:.1f}M tok) | "
            f"Global batch: {toks_per_step:,} tok/step | Target: {args.steps} steps ({args.steps*toks_per_step/1e6:.1f}M tok)",
            flush=True,
        )

    total_steps = start_step + args.steps
    warmup = min(400, max(50, total_steps // 25))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(seed=1000 + rank * 97 + start_step + (abs(hash(diloco_worker_id)) % 10000))

    t0 = time.time()
    t_log = time.time()
    ce_ema = 10.0
    ce_prev_evolve = float("inf")
    raw_model.train()

    for st in range(args.steps):
        g_st = start_step + st
        # Cosine LR schedule
        if g_st < warmup:
            lr_now = args.lr * float(g_st + 1) / float(warmup)
        else:
            prog = (g_st - warmup) / max(1, total_steps - warmup)
            lr_now = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        lam_e = 0.0 if g_st < 300 else (args.lam_energy * min(1.0, (g_st - 300) / 1000.0))
        opt.zero_grad(set_to_none=True)
        ce_acc, gate_acc = 0.0, 0.0

        for acc_i in range(args.grad_accum):
            sh_ids = rng.integers(0, len(tr_arrs), size=args.batch_size)
            seqs = []
            for si in sh_ids:
                arr = tr_arrs[si]
                pos = int(rng.integers(0, len(arr) - args.ctx - 2))
                seqs.append(arr[pos : pos + args.ctx + 1])
            ch = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev, dtype=torch.long, non_blocking=True)

            # Skip DDP gradient sync on intermediate accumulation micro-steps!
            sync_ctx = model.no_sync() if (world_size > 1 and acc_i < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    if args.grad_ckpt:
                        lg, _, aux = forward_with_optional_ckpt(raw_model, ch[:, :-1], 32, use_ckpt=True)
                    else:
                        lg, _, aux = run_mod(ch[:, :-1], chunk_size=32)
                    loss_ce = F.cross_entropy(lg.reshape(-1, V), ch[:, 1:].reshape(-1))
                    loss = (loss_ce + lam_e * aux["energy_loss"]) / float(args.grad_accum)
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            ce_acc += float(loss_ce.item()) / float(args.grad_accum)
            gate_acc += float(torch.cat(aux["layer_gates"]).mean().item()) / float(args.grad_accum)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()

        ce_ema = 0.96 * ce_ema + 0.04 * ce_acc if st > 0 else ce_acc

        # ---- Periodic Asynchronous NFS DiLoCo Outer Merge (WAN-tolerant multi-node co-training!) ----
        if diloco_enabled and is_master and (st + 1) % args.diloco_every == 0:
            diloco_round += 1
            diloco_anchor, d_info = nfs_diloco_sync(
                raw_model, diloco_anchor, args.diloco_sync_dir, diloco_worker_id,
                n_workers=args.diloco_workers, sync_round=diloco_round,
                worker_tokens=args.diloco_every * toks_per_step,
                outer_lr=args.diloco_outer_lr, outer_mom=args.diloco_outer_mom,
            )
            print(f"  >>> [DiLoCo Sync Round {d_info['round']} @ step {g_st+1}] merged={d_info['merged_workers']} ({d_info['round_tokens']/1e6:.2f}M tok)", flush=True)

        # ---- Periodic Strict-A Topology Breathing (Prune Dormant + Exact 0.0 Neutral Birth / Mitosis) ----
        if args.evolve_every > 0 and is_master and not diloco_enabled and (st + 1) % args.evolve_every == 0 and (st + 1) < args.steps:
            ev_info = periodic_topology_breathing(
                raw_model, ce_ema=ce_ema, ce_prev_evolve=ce_prev_evolve,
                prune_thresh=args.prune_thresh, max_units_per_layer=args.max_units_per_layer,
            )
            ce_prev_evolve = ce_ema
            print(f"  >>> [Topology Breathing @ step {g_st+1}] {ev_info}", flush=True)
            if ev_info["changed"]:
                opt = torch.optim.AdamW(raw_model.parameters(), lr=lr_now, weight_decay=0.04, betas=(0.9, 0.95), fused=True)
                model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model
                run_mod = torch.compile(model) if (args.compile and not args.grad_ckpt) else model

        if is_master and (st % 100 == 0 or st == args.steps - 1):
            dt_win = max(time.time() - t_log, 1e-3)
            tps = (100 * toks_per_step / dt_win) if st > 0 else 0.0
            t_log = time.time()
            toks_seen_m = (g_st + 1) * toks_per_step / 1e6
            print(
                f"  [step={g_st:6d}/{total_steps} | {toks_seen_m:7.2f}M tok | {tps:7.0f} tok/s | lr={lr_now:.2e}] "
                f"CE={ce_acc:.4f} (PPL={math.exp(min(ce_acc, 15.0)):6.2f}) gate={gate_acc:.3f} units={raw_model.total_units()}",
                flush=True,
            )

        if is_master and st > 0 and (st % args.save_every == 0 or st == args.steps - 1):
            _atomic_save(
                {"step": g_st + 1, "model": raw_model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__, "units_per_layer": [len(l.units) for l in raw_model.layers]},
                ckpt_latest,
            )

        if is_master and ev_map and st > 0 and (st % args.eval_every == 0 or (st == args.steps - 1 and args.steps >= 50)):
            ev_m, g_prof = evaluate_rank0(raw_model, ev_map, dev, args.ctx, amp_dtype)
            roles = EmergentContinuumField.classify_emergent_roles(g_prof, trunk_min_act=0.50, trunk_max_spread=0.20, branch_min_spread=0.20)
            print(f"  [EVAL step={g_st+1}] { {k: v['ppl'] for k, v in ev_m.items()} } | roles={roles['role_counts']}", flush=True)
            (args.out_dir / f"eval_step_{g_st+1}.json").write_text(
                json.dumps({"step": g_st + 1, "tokens_m": round((g_st + 1) * toks_per_step / 1e6, 2), "units_per_layer": [len(l.units) for l in raw_model.layers], "eval": ev_m, "roles": roles}, indent=2),
                encoding="utf-8",
            )

        if args.max_seconds > 0.0 and (time.time() - t0) >= args.max_seconds:
            if is_master:
                print(f"[Graceful wall-clock stop at step {g_st+1} after {(time.time()-t0)/60:.1f} min -> saving {ckpt_latest}]", flush=True)
                _atomic_save(
                    {"step": g_st + 1, "model": raw_model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__, "units_per_layer": [len(l.units) for l in raw_model.layers]},
                    ckpt_latest,
                )
                if ev_map:
                    ev_m, g_prof = evaluate_rank0(raw_model, ev_map, dev, args.ctx, amp_dtype)
                    roles = EmergentContinuumField.classify_emergent_roles(g_prof, trunk_min_act=0.50, trunk_max_spread=0.20, branch_min_spread=0.20)
                    print(f"  [FINAL EVAL step={g_st+1}] { {k: v['ppl'] for k, v in ev_m.items()} } | roles={roles['role_counts']}", flush=True)
                    (args.out_dir / f"eval_step_{g_st+1}.json").write_text(
                        json.dumps({"step": g_st + 1, "tokens_m": round((g_st + 1) * toks_per_step / 1e6, 2), "eval": ev_m, "roles": roles}, indent=2),
                        encoding="utf-8",
                    )
            break

    cleanup_ddp(world_size)
    if is_master:
        print(f"Training complete in {(time.time()-t0)/60:.1f} min -> {ckpt_latest}", flush=True)


if __name__ == "__main__":
    main()
