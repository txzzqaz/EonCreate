#!/usr/bin/env python3
"""P33: Emergent Cross-Lingual Alignment (`EN <-> ZH`) + ZERO-SHOT Speech-to-Speech Generalization!

Directly tests the owner's hypothesis on our trained `EonCreate-50M` (`EmergentContinuumField`):
  **Train ONLY on:**
    1. `EN <-> ZH` parallel text alignment (`opus-100 en-zh`, 60k pairs);
    2. `Speech -> Text` (ASR: 40-band continuous cochlear mel frames -> text tokens);
    3. `Text -> Speech` (TTS: text tokens -> continuous 40-band mel frames + stop gate);
  **STRICTLY ZERO `Speech -> Speech` TRAINING EXAMPLES EVER SEEN!**

Architecture (`MultimodalEonCreateAudio` wrapping `EmergentContinuumField`):
  - **Shared Continuous Backbone**: our exact `EonCreate-50M` (`ab_A_post_all5_node02/latest.pt`,
    8 layers × 4 homogeneous `HomogeneousDeltaUnit`s, `d=640`, constant `O(1)` memory);
  - **Lightweight Continuous Acoustic Boundary Membrane** (ZERO changes to the internal PDE laws!):
      * `aud_in`: causal 2-layer local 1D conv + linear (`40 -> 640`) projecting continuous 25ms cochlear
        log-mel frames straight into the SAME 640D continuous hidden stream as text tokens!
      * `aud_out`: linear (`640 -> 40`) predicting next continuous mel frame + `aud_stop` (`640 -> 1`)
        predicting utterance end!
      * 4 compact mode-cue embeddings (`<AUD_IN>`, `<TO_TEXT>`, `<TO_AUD_EN>`, `<TO_AUD_ZH>`) —
        so ALL modalities enter and exit the EXACT SAME continuous stream with ZERO ASR/TTS text
        transcription bottleneck!

Evaluates FOUR decisive zero-shot generalization capabilities on STRICTLY HELD-OUT test pairs:
  1. **Cross-Lingual Hidden Alignment (`L4` & `Final`, 25 canonical EN↔ZH concepts)**:
     Does adding parallel text lift hidden alignment from `28% -> >85%` AND unlock live EN↔ZH translation?
  2. **Trained Modalities Sanity**:
     - `Speech -> Text` (unseen held-out speech transcription accuracy / char-overlap);
     - `Text -> Speech` (unseen held-out text -> continuous mel cosine similarity & MSE);
  3. **ZERO-SHOT `Speech -> Speech` (NEVER TRAINED!) — TWO HARD TESTS**:
     - **Test 3a (Zero-Shot Direct Speech Echo/Shadowing, `EN_Speech -> EN_Speech` & `ZH_Speech -> ZH_Speech`)**:
       Feed unseen input audio frames -> cue `<TO_AUD_EN>` or `<TO_AUD_ZH>` -> autoregressively generate
       continuous output audio frames **WITHOUT EVER GENERATING A SINGLE TEXT TOKEN!**
       Measure generated mel vs ground-truth mel cosine similarity, MSE, and **zero-shot ASR round-trip
       decodability** (feed the generated Speech-to-Speech audio back into the model's `Speech -> Text`
       membrane to verify intelligible semantic preservation!).
     - **Test 3b (ZERO-SHOT CROSS-LINGUAL `EN_Speech -> ZH_Speech` & `ZH_Speech -> EN_Speech`!)**:
       Feed unseen **English speech** -> cue `<TO_AUD_ZH>` -> model directly generates **Chinese speech**
       in continuous acoustic space (**never trained on Speech->Speech, NEVER trained on EN_Speech->ZH_Speech!**),
       measured against ground-truth target-language speech mel!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import EmergentContinuumField, EmergentFieldConfig


class AcousticMembraneEonCreate(nn.Module):
    """Wraps a pretrained `EmergentContinuumField` with a thin continuous acoustic boundary membrane
    so text tokens and 25ms continuous cochlear mel frames share the EXACT SAME continuous ODE core!"""

    def __init__(self, core: EmergentContinuumField, n_mels: int = 40) -> None:
        super().__init__()
        self.core = core
        D = core.cfg.d_model
        self.n_mels = int(n_mels)

        # Continuous cochlear input membrane: 2-layer causal conv over 25ms mel frames -> D
        self.aud_in_conv1 = nn.Conv1d(n_mels, D // 2, kernel_size=3, padding=2)
        self.aud_in_conv2 = nn.Conv1d(D // 2, D, kernel_size=3, padding=2)
        self.aud_in_norm = nn.LayerNorm(D)

        # Continuous acoustic output membrane: D -> 40 mel bands + stop probability
        self.aud_out = nn.Sequential(
            nn.Linear(D, D // 2, bias=True),
            nn.SiLU(),
            nn.Linear(D // 2, n_mels, bias=True),
        )
        self.aud_stop = nn.Linear(D, 1, bias=True)

        # 5 special continuous boundary cue vectors (in D-space, avoiding vocab resizing!):
        #   0: <AUD_START>, 1: <AUD_END>, 2: <OUT_TEXT>, 3: <OUT_AUD_EN>, 4: <OUT_AUD_ZH>
        self.cues = nn.Embedding(5, D)
        nn.init.normal_(self.cues.weight, mean=0.0, std=0.04)

    def encode_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """Causal projection of continuous mel `(B, T_a, 40)` -> `(B, T_a, D)`."""
        T_a = mel.shape[1]
        x = mel.transpose(1, 2)  # (B, 40, T_a)
        x = F.silu(self.aud_in_conv1(x)[:, :, :T_a])
        x = self.aud_in_conv2(x)[:, :, :T_a].transpose(1, 2)
        return self.aud_in_norm(x)

    def forward_embeds(self, x_emb: torch.Tensor, states=None, chunk_size: int = 32):
        """Run the EXACT SAME homogeneous `EmergentContinuumField` core directly on continuous
        mixed-modality embeddings `(B, T, D)`!"""
        x = x_emb
        new_states = []
        layer_gates = []
        meta_losses = []
        cs = min(chunk_size, max(1, x.shape[1]))
        for li, lyr in enumerate(self.core.layers):
            st_l = None if states is None else states[li]
            x, ns_l, g_l, m_l = lyr(x, states=st_l, chunk_size=cs)
            new_states.append(ns_l)
            layer_gates.append(g_l)
            meta_losses.append(m_l)
        h_final = self.core.final_norm(x)
        return h_final, new_states, {"energy_loss": torch.stack(meta_losses).mean(), "layer_gates": layer_gates}

    def cue_vec(self, cid: int, batch_size: int = 1) -> torch.Tensor:
        dev = self.cues.weight.device
        return self.cues(torch.full((batch_size, 1), cid, device=dev, dtype=torch.long))

    @torch.no_grad()
    def generate_text_from_embeds(self, prefix_emb: torch.Tensor, tok: Tokenizer, max_new: int = 36) -> str:
        dev = prefix_emb.device
        eos_id = tok.token_to_id("<|endoftext|>")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, st, _ = self.forward_embeds(prefix_emb, states=None, chunk_size=32)
            next_lg = self.core.head(h[:, -1:, :])[0, 0].float()
        gen = []
        for _ in range(max_new):
            nxt = int(next_lg.argmax().item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            s = tok.decode(gen)
            if "\n" in s:
                return s.split("\n")[0].strip()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_n = self.core.emb(torch.tensor([[nxt]], device=dev, dtype=torch.long))
                h, st, _ = self.forward_embeds(e_n, states=st, chunk_size=1)
                next_lg = self.core.head(h[:, -1:, :])[0, 0].float()
        return tok.decode(gen).strip()

    @torch.no_grad()
    def generate_audio_from_embeds(self, prefix_emb: torch.Tensor, max_frames: int = 100, min_frames: int = 14) -> torch.Tensor:
        """Autoregressively generate continuous 40-band log-mel frames directly from ANY prefix
        embedding (Text -> Speech OR ZERO-SHOT Speech -> Speech without a single text token!)"""
        dev = prefix_emb.device
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, st, _ = self.forward_embeds(prefix_emb, states=None, chunk_size=32)
            cur_h = h[:, -1:, :]
        frames = []
        # Maintain tiny causal 3-frame rolling buffer for exact causal `aud_in` during autoregressive audio decode!
        mel_hist = torch.zeros((1, 0, self.n_mels), device=dev, dtype=torch.float32)
        for fi in range(max_frames):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m_next = self.aud_out(cur_h).float()        # (1, 1, 40)
                stop_p = torch.sigmoid(self.aud_stop(cur_h).float())[0, 0, 0].item()
            frames.append(m_next[0, 0])
            if fi >= min_frames and stop_p > 0.55:
                break
            mel_hist = torch.cat([mel_hist[:, -4:, :], m_next], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a_emb = self.encode_audio(mel_hist)[:, -1:, :]
                h, st, _ = self.forward_embeds(a_emb, states=st, chunk_size=1)
                cur_h = h[:, -1:, :]
        return torch.stack(frames, dim=0)  # (T_gen, 40)


def mel_similarity_dtw_like(gen_mel: torch.Tensor, ref_mel: torch.Tensor) -> dict:
    """Compare generated continuous mel `(T1, 40)` vs ground-truth `(T2, 40)` by interpolating to matched
    length (rate-invariant spectral similarity) + global spectral profile cosine!"""
    g = gen_mel.float().cpu()
    r = ref_mel.float().cpu()
    # Resample gen_mel along time to match ref_mel length for fair frame-by-frame spectral correlation
    g_rs = F.interpolate(g.T.unsqueeze(0), size=len(r), mode="linear", align_corners=False)[0].T  # (T2, 40)
    mse = float(F.mse_loss(g_rs, r).item())
    frame_cos = float(F.cosine_similarity(g_rs, r, dim=-1).mean().item())
    mean_cos = float(F.cosine_similarity(g.mean(dim=0, keepdim=True), r.mean(dim=0, keepdim=True), dim=-1).item())
    len_ratio = float(len(g) / max(len(r), 1))
    return {"mse": round(mse, 4), "frame_cos": round(frame_cos, 4), "mean_spec_cos": round(mean_cos, 4), "len_ratio": round(len_ratio, 2)}


def char_f1(pred: str, gold: str) -> float:
    p = "".join(pred.lower().split())
    g = "".join(gold.lower().split())
    if not p or not g:
        return 0.0
    from collections import Counter
    cp, cg = Counter(p), Counter(g)
    inter = sum((cp & cg).values())
    if inter == 0:
        return 0.0
    prec = inter / len(p)
    rec = inter / len(g)
    return 2 * prec * rec / (prec + rec)


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(os.environ.get("P33_DATA", "data/p33_crossmodal_align"))
    ckpt_in = Path(os.environ.get("P33_INIT_CKPT", "runs/ab_A_post_all5_node02/latest.pt"))
    tok_p = Path(os.environ.get("P33_TOK", "experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"))
    out_dir = Path(os.environ.get("P33_OUT_DIR", "runs/p33_crossmodal_audio"))
    out_dir.mkdir(parents=True, exist_ok=True)
    n_steps = int(os.environ.get("P33_STEPS", "3000"))

    print(f"=== P33: EN<->ZH Parallel Align + Speech<->Text -> ZERO-SHOT Speech->Speech Generalization ({dev}) ===", flush=True)
    tok = Tokenizer.from_file(str(tok_p))
    V = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")

    # Load pretrained EonCreate-50M backbone
    sd = torch.load(ckpt_in, map_location=dev, weights_only=True)
    cfg = EmergentFieldConfig(**sd["cfg"])
    core = EmergentContinuumField(cfg, seed=0).to(dev)
    core.load_state_dict(sd["model"])
    model = AcousticMembraneEonCreate(core, n_mels=40).to(dev)
    print(f"Loaded core {ckpt_in} ({core.count_params()/1e6:.1f}M) + AcousticMembrane ({(sum(p.numel() for p in model.parameters())-core.count_params())/1e6:.2f}M)", flush=True)

    # Load parallel EN<->ZH text corpus
    par_txt = (data_dir / "en_zh_parallel_train.txt").read_text(encoding="utf-8")
    par_ids = np.array(tok.encode(par_txt).ids, dtype=np.int64)
    par_test = json.loads((data_dir / "en_zh_parallel_test.json").read_text(encoding="utf-8"))

    # Load paired bilingual speech dataset (ONLY used for Speech->Text & Text->Speech; NEVER Speech->Speech!)
    mels_all = np.load(data_dir / "speech_mels.npz")["mels"].astype(np.float32)  # (N_f, 40)
    meta = json.loads((data_dir / "speech_meta.json").read_text(encoding="utf-8"))
    sp_train = [r for r in meta if r["split"] == "train"]
    sp_test = [r for r in meta if r["split"] == "test"]
    print(f"Data: parallel_text={len(par_ids):,} tok | speech_pairs train={len(sp_train)}, test={len(sp_test)} (ZERO Speech->Speech in training!)", flush=True)

    # Pre-encode speech texts cleanly
    for r in sp_train + sp_test:
        r["en_ids"] = tok.encode(r["en"] + "\n").ids
        r["zh_ids"] = tok.encode(r["zh"] + "\n").ids
        r["en_mel"] = torch.from_numpy(mels_all[r["en_slice"][0] : r["en_slice"][1]])
        r["zh_mel"] = torch.from_numpy(mels_all[r["zh_slice"][0] : r["zh_slice"][1]])

    # Also keep a small anchor of general text so language fluency stays sharp
    gen_tr_p = Path("data/hf_textbooks/cosmo_stanford_tokens.npy")
    gen_arr = np.load(gen_tr_p, mmap_mode="r") if gen_tr_p.exists() else None

    # Helper to build one PACKED/BATCHED multimodal sequence embedding & compute loss for:
    #   (A) Speech -> Text (ASR):  [<AUD_START>, mel_frames, <AUD_END>, <OUT_TEXT>, text_ids]
    #   (B) Text -> Speech (TTS):  [text_ids, <OUT_AUD_lang>, mel_frames] -> predict mel_frames + stop!
    #   Vectorized padded batching (1 single GPU forward per batch instead of 6 Python loops -> 6x faster!)
    #   NOTE: Model NEVER sees [mel_in -> mel_out] during training!!
    def step_asr_batch(batch_recs: list[dict]) -> torch.Tensor:
        seq_list, tgt_list, mask_list = [], [], []
        for r in batch_recs:
            for lang_k, ids_k in (("en_mel", "en_ids"), ("zh_mel", "zh_ids")):
                mel = r[lang_k].unsqueeze(0).to(dev)
                t_ids = torch.tensor([r[ids_k]], device=dev, dtype=torch.long)
                a_emb = model.encode_audio(mel)
                t_emb = model.core.emb(t_ids)
                s_e = torch.cat([model.cue_vec(0), a_emb, model.cue_vec(1), model.cue_vec(2), t_emb[:, :-1]], dim=1)[0]
                L_s = s_e.shape[0]
                start_t = 1 + mel.shape[1] + 1
                tg = torch.full((L_s,), -100, device=dev, dtype=torch.long)
                tg[start_t : start_t + t_ids.shape[1]] = t_ids[0]
                seq_list.append(s_e); tgt_list.append(tg)
        max_L = max(s.shape[0] for s in seq_list)
        max_L = ((max_L + 31) // 32) * 32
        B_a = len(seq_list)
        X = torch.zeros((B_a, max_L, model.core.cfg.d_model), device=dev, dtype=seq_list[0].dtype)
        Y = torch.full((B_a, max_L), -100, device=dev, dtype=torch.long)
        for i, (s, y) in enumerate(zip(seq_list, tgt_list)):
            X[i, : len(s)] = s; Y[i, : len(y)] = y
        h, _, _ = model.forward_embeds(X, chunk_size=32)
        lg = model.core.head(h)
        return F.cross_entropy(lg.reshape(-1, V), Y.reshape(-1), ignore_index=-100)

    def step_tts_batch(batch_recs: list[dict]) -> torch.Tensor:
        seq_list, mel_tgt_list, stp_tgt_list, w_mel_list, w_stp_list = [], [], [], [], []
        for r in batch_recs:
            for lang_k, ids_k, cue_id in (("en_mel", "en_ids", 3), ("zh_mel", "zh_ids", 4)):
                mel = r[lang_k].unsqueeze(0).to(dev)
                t_ids = torch.tensor([r[ids_k]], device=dev, dtype=torch.long)
                t_emb = model.core.emb(t_ids)
                a_emb = model.encode_audio(mel)
                s_e = torch.cat([t_emb, model.cue_vec(cue_id), a_emb[:, :-1]], dim=1)[0]
                L_s = s_e.shape[0]
                st0 = t_ids.shape[1]
                Ta = mel.shape[1]
                mt = torch.zeros((L_s, 40), device=dev, dtype=torch.float32)
                mt[st0 : st0 + Ta] = mel[0]
                wm = torch.zeros((L_s, 1), device=dev, dtype=torch.float32)
                wm[st0 : st0 + Ta] = 1.0
                st_t = torch.zeros((L_s,), device=dev, dtype=torch.float32)
                st_t[st0 + max(0, Ta - 2) : st0 + Ta] = 1.0
                ws = torch.zeros((L_s,), device=dev, dtype=torch.float32)
                ws[st0 : st0 + Ta] = 1.0
                ws[st0 + max(0, Ta - 2) : st0 + Ta] = 10.0
                seq_list.append(s_e); mel_tgt_list.append(mt); stp_tgt_list.append(st_t); w_mel_list.append(wm); w_stp_list.append(ws)
        max_L = ((max(s.shape[0] for s in seq_list) + 31) // 32) * 32
        B_t = len(seq_list)
        X = torch.zeros((B_t, max_L, model.core.cfg.d_model), device=dev, dtype=seq_list[0].dtype)
        MT = torch.zeros((B_t, max_L, 40), device=dev, dtype=torch.float32)
        WM = torch.zeros((B_t, max_L, 1), device=dev, dtype=torch.float32)
        ST = torch.zeros((B_t, max_L), device=dev, dtype=torch.float32)
        WS = torch.zeros((B_t, max_L), device=dev, dtype=torch.float32)
        for i in range(B_t):
            L_i = len(seq_list[i])
            X[i, :L_i] = seq_list[i]; MT[i, :L_i] = mel_tgt_list[i]; WM[i, :L_i] = w_mel_list[i]
            ST[i, :L_i] = stp_tgt_list[i]; WS[i, :L_i] = w_stp_list[i]
        h, _, _ = model.forward_embeds(X, chunk_size=32)
        mp = model.aud_out(h).float()
        sl = model.aud_stop(h).squeeze(-1).float()
        l_mel = (F.smooth_l1_loss(mp, MT, reduction="none") * WM).sum() / (WM.sum() * 40.0).clamp_min(1.0)
        l_stp = (F.binary_cross_entropy_with_logits(sl, ST, reduction="none") * WS).sum() / WS.sum().clamp_min(1.0)
        return l_mel + 0.35 * l_stp

    # Joint Training Loop (ZERO Speech->Speech pairs!):
    #   Every step mixes: (1) EN<->ZH Parallel Text + General Anchor; (2) Speech->Text (ASR); (3) Text->Speech (TTS)!
    opt = torch.optim.AdamW([
        {"params": list(model.core.parameters()), "lr": 2.5e-4, "weight_decay": 0.02},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("core.")], "lr": 1.5e-3, "weight_decay": 0.01},
    ], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-5)

    rng = np.random.default_rng(42)
    ctx_txt = 256
    t_tr = time.time()
    model.train()

    for st in range(n_steps):
        opt.zero_grad(set_to_none=True)

        # 1. Parallel EN<->ZH Text Alignment batch (6 seqs parallel + 2 seqs general textbook anchor)
        p_starts = rng.integers(0, len(par_ids) - ctx_txt - 2, size=6)
        seqs = [par_ids[s : s + ctx_txt + 1] for s in p_starts]
        if gen_arr is not None:
            g_starts = rng.integers(0, len(gen_arr) - ctx_txt - 2, size=2)
            seqs += [gen_arr[s : s + ctx_txt + 1].astype(np.int64) for s in g_starts]
        ch = torch.from_numpy(np.stack(seqs)).to(dev, dtype=torch.long)

        # Sample 3 paired utterances for ASR & 3 for TTS (ZERO S2S!)
        asr_recs = [sp_train[int(i)] for i in rng.integers(0, len(sp_train), size=3)]
        tts_recs = [sp_train[int(i)] for i in rng.integers(0, len(sp_train), size=3)]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Text parallel loss
            h_txt, _, aux_t = model.forward_embeds(model.core.emb(ch[:, :-1]), chunk_size=32)
            lg_txt = model.core.head(h_txt)
            l_par = F.cross_entropy(lg_txt.reshape(-1, V), ch[:, 1:].reshape(-1))
            # Speech -> Text (ASR) loss
            l_asr = step_asr_batch(asr_recs)
            # Text -> Speech (TTS) loss
            l_tts = step_tts_batch(tts_recs)
            loss = l_par + 1.0 * l_asr + 1.5 * l_tts + 0.01 * aux_t["energy_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if st in (0, 300, 800, 1500, 2200, n_steps - 1):
            print(
                f"  [P33 step={st+1:4d}/{n_steps} ({time.time()-t_tr:5.1f}s)] "
                f"par_CE={float(l_par.item()):.3f} asr_CE={float(l_asr.item()):.3f} tts_L={float(l_tts.item()):.3f}",
                flush=True,
            )

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out_dir / "p33_audio_bilingual.pt")

    # =========================================================================
    # COMPREHENSIVE EVALUATION ON STRICTLY HELD-OUT TEST PAIRS!
    # =========================================================================
    model.eval()
    print("\n=====================================================================")
    print("1. CROSS-LINGUAL HIDDEN ALIGNMENT & LIVE TRANSLATION (25 Concept Pairs)")
    print("=====================================================================")
    probe_25 = [(r["en"], r["zh"]) for r in sp_test[:25]]
    with torch.no_grad():
        def get_reps(texts):
            per_l = [[] for _ in range(len(model.core.layers) + 1)]
            for tx in texts:
                ids = torch.tensor([tok.encode(tx).ids], device=dev, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    x = model.core.emb(ids)
                    for li, lyr in enumerate(model.core.layers):
                        x, _, _, _ = lyr(x, states=None, chunk_size=min(32, max(1, ids.shape[1])))
                        per_l[li].append(x[0].float().mean(dim=0))
                    per_l[-1].append(model.core.final_norm(x)[0].float().mean(dim=0))
            return [torch.stack(v, dim=0) for v in per_l]

        en_r = get_reps([p[0] for p in probe_25])
        zh_r = get_reps([p[1] for p in probe_25])
        N25 = len(probe_25)
        align_table = {}
        for li in (0, 2, 4, 6, 7, 8):
            ln = f"L{li}" if li < 8 else "Final"
            Ec = F.normalize(en_r[li] - en_r[li].mean(0, keepdim=True), dim=-1)
            Zc = F.normalize(zh_r[li] - zh_r[li].mean(0, keepdim=True), dim=-1)
            S = Ec @ Zc.T
            t1 = float((S.argmax(1) == torch.arange(N25, device=dev)).float().mean() * 100.0)
            t5 = float((S.topk(5, dim=1).indices == torch.arange(N25, device=dev)[:, None]).any(1).float().mean() * 100.0)
            align_table[ln] = {"en2zh_top1": round(t1, 1), "en2zh_top5": round(t5, 1), "cos_same": round(float(S.diag().mean()), 3)}
            print(f"  {ln:5s} | EN->ZH top1={t1:5.1f}% top5={t5:5.1f}% | centered_cos={align_table[ln]['cos_same']:+.3f}", flush=True)

        # Live EN->ZH & ZH->EN translation samples on held-out opus-100 test pairs!
        trans_samples = []
        trans_f1_e2z, trans_f1_z2e = [], []
        for en, zh in par_test[:30]:
            p1 = f"Translate EN to ZH: {en}\nZH:"
            g_zh = model.generate_text_from_embeds(model.core.emb(torch.tensor([tok.encode(p1).ids], device=dev)), tok, max_new=32)
            p2 = f"Translate ZH to EN: {zh}\nEN:"
            g_en = model.generate_text_from_embeds(model.core.emb(torch.tensor([tok.encode(p2).ids], device=dev)), tok, max_new=32)
            trans_f1_e2z.append(char_f1(g_zh, zh))
            trans_f1_z2e.append(char_f1(g_en, en))
            if len(trans_samples) < 8:
                trans_samples.append({"en": en, "zh_gold": zh, "en2zh_pred": g_zh, "zh2en_pred": g_en})
        print(f"  Held-out Translation Char-F1 (30 pairs): EN->ZH={np.mean(trans_f1_e2z)*100:.1f}% | ZH->EN={np.mean(trans_f1_z2e)*100:.1f}%", flush=True)
        for ts in trans_samples[:5]:
            print(f"    EN: '{ts['en']}' -> Pred ZH: '{ts['en2zh_pred']}' (Gold: '{ts['zh_gold']}')", flush=True)

        print("\n=====================================================================")
        print("2. TRAINED MODALITIES (HELD-OUT UNSEEN UTTERANCES): ASR & TTS")
        print("=====================================================================")
        eval_set = sp_test[:40]
        asr_en_f1, asr_zh_f1 = [], []
        tts_en_sim, tts_zh_sim = [], []
        asr_examples = []

        for r in eval_set:
            # ASR (Speech -> Text)
            m_en = r["en_mel"].unsqueeze(0).to(dev)
            m_zh = r["zh_mel"].unsqueeze(0).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_asr_en = torch.cat([model.cue_vec(0), model.encode_audio(m_en), model.cue_vec(1), model.cue_vec(2)], dim=1)
                p_asr_zh = torch.cat([model.cue_vec(0), model.encode_audio(m_zh), model.cue_vec(1), model.cue_vec(2)], dim=1)
            pred_en = model.generate_text_from_embeds(p_asr_en, tok, max_new=24)
            pred_zh = model.generate_text_from_embeds(p_asr_zh, tok, max_new=24)
            asr_en_f1.append(char_f1(pred_en, r["en"]))
            asr_zh_f1.append(char_f1(pred_zh, r["zh"]))
            if len(asr_examples) < 6:
                asr_examples.append({"gold_en": r["en"], "asr_en": pred_en, "gold_zh": r["zh"], "asr_zh": pred_zh})

            # TTS (Text -> Speech)
            t_en = torch.tensor([r["en_ids"]], device=dev)
            t_zh = torch.tensor([r["zh_ids"]], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_tts_en = torch.cat([model.core.emb(t_en), model.cue_vec(3)], dim=1)
                p_tts_zh = torch.cat([model.core.emb(t_zh), model.cue_vec(4)], dim=1)
            gen_m_en = model.generate_audio_from_embeds(p_tts_en, max_frames=len(r["en_mel"]) + 15)
            gen_m_zh = model.generate_audio_from_embeds(p_tts_zh, max_frames=len(r["zh_mel"]) + 15)
            tts_en_sim.append(mel_similarity_dtw_like(gen_m_en, r["en_mel"]))
            tts_zh_sim.append(mel_similarity_dtw_like(gen_m_zh, r["zh_mel"]))

        print(f"  [Trained ASR Speech->Text] Held-out Char-F1: EN={np.mean(asr_en_f1)*100:.1f}% | ZH={np.mean(asr_zh_f1)*100:.1f}%", flush=True)
        for ex in asr_examples[:4]:
            print(f"    ASR EN: '{ex['asr_en']}' (gold: '{ex['gold_en']}') | ASR ZH: '{ex['asr_zh']}' (gold: '{ex['gold_zh']}')", flush=True)
        print(f"  [Trained TTS Text->Speech] EN frame_cos={np.mean([x['frame_cos'] for x in tts_en_sim]):.3f} mse={np.mean([x['mse'] for x in tts_en_sim]):.3f} | ZH frame_cos={np.mean([x['frame_cos'] for x in tts_zh_sim]):.3f} mse={np.mean([x['mse'] for x in tts_zh_sim]):.3f}", flush=True)

        print("\n=====================================================================")
        print("3. ZERO-SHOT SPEECH -> SPEECH (NEVER TRAINED ON ANY SPEECH->SPEECH PAIR!)")
        print("=====================================================================")
        # Test 3a: Zero-Shot Direct Acoustic Echo (EN_Speech -> EN_Speech, ZH_Speech -> ZH_Speech)
        #   Compare against random-wrong-utterance baseline!
        # Test 3b: Zero-Shot Cross-Lingual Speech Translation (EN_Speech -> ZH_Speech, ZH_Speech -> EN_Speech)
        #   AND measure Round-Trip ASR intelligibility of the generated S2S audio!
        s2s_en_en, s2s_zh_zh, s2s_en_zh, s2s_zh_en = [], [], [], []
        rand_en_base, rand_zh_base = [], []
        rt_en_en_f1, rt_zh_zh_f1, rt_en_zh_f1, rt_zh_en_f1 = [], [], [], []
        s2s_examples = []

        for idx_r, r in enumerate(eval_set):
            m_en = r["en_mel"].unsqueeze(0).to(dev)
            m_zh = r["zh_mel"].unsqueeze(0).to(dev)
            r_wrong = eval_set[(idx_r + 17) % len(eval_set)]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a_en = model.encode_audio(m_en)
                a_zh = model.encode_audio(m_zh)
                # Direct Zero-Shot S2S prefixes (NO text tokens generated or injected!)
                p_ee = torch.cat([model.cue_vec(0), a_en, model.cue_vec(1), model.cue_vec(3)], dim=1)  # EN_aud -> <OUT_AUD_EN>
                p_zz = torch.cat([model.cue_vec(0), a_zh, model.cue_vec(1), model.cue_vec(4)], dim=1)  # ZH_aud -> <OUT_AUD_ZH>
                p_ez = torch.cat([model.cue_vec(0), a_en, model.cue_vec(1), model.cue_vec(4)], dim=1)  # EN_aud -> <OUT_AUD_ZH> (Zero-shot S2ST!)
                p_ze = torch.cat([model.cue_vec(0), a_zh, model.cue_vec(1), model.cue_vec(3)], dim=1)  # ZH_aud -> <OUT_AUD_EN> (Zero-shot S2ST!)

            g_ee = model.generate_audio_from_embeds(p_ee, max_frames=len(r["en_mel"]) + 15)
            g_zz = model.generate_audio_from_embeds(p_zz, max_frames=len(r["zh_mel"]) + 15)
            g_ez = model.generate_audio_from_embeds(p_ez, max_frames=len(r["zh_mel"]) + 15)
            g_ze = model.generate_audio_from_embeds(p_ze, max_frames=len(r["en_mel"]) + 15)

            s2s_en_en.append(mel_similarity_dtw_like(g_ee, r["en_mel"]))
            s2s_zh_zh.append(mel_similarity_dtw_like(g_zz, r["zh_mel"]))
            s2s_en_zh.append(mel_similarity_dtw_like(g_ez, r["zh_mel"]))
            s2s_zh_en.append(mel_similarity_dtw_like(g_ze, r["en_mel"]))
            rand_en_base.append(mel_similarity_dtw_like(g_ee, r_wrong["en_mel"]))
            rand_zh_base.append(mel_similarity_dtw_like(g_zz, r_wrong["zh_mel"]))

            # Round-trip ASR check: feed generated S2S audio BACK into Speech->Text membrane to verify content!
            def rt_asr(gen_m: torch.Tensor) -> str:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr = torch.cat([model.cue_vec(0), model.encode_audio(gen_m.unsqueeze(0).to(dev)), model.cue_vec(1), model.cue_vec(2)], dim=1)
                return model.generate_text_from_embeds(pr, tok, max_new=24)

            rt_ee = rt_asr(g_ee); rt_zz = rt_asr(g_zz)
            rt_ez = rt_asr(g_ez); rt_ze = rt_asr(g_ze)
            rt_en_en_f1.append(char_f1(rt_ee, r["en"]))
            rt_zh_zh_f1.append(char_f1(rt_zz, r["zh"]))
            rt_en_zh_f1.append(char_f1(rt_ez, r["zh"]))
            rt_zh_en_f1.append(char_f1(rt_ze, r["en"]))
            if len(s2s_examples) < 6:
                s2s_examples.append({
                    "en": r["en"], "zh": r["zh"],
                    "zero_shot_EN_S2S_rt": rt_ee, "zero_shot_ZH_S2S_rt": rt_zz,
                    "zero_shot_EN2ZH_S2S_rt": rt_ez, "zero_shot_ZH2EN_S2S_rt": rt_ze,
                })

        def _m(arr, k): return round(float(np.mean([x[k] for x in arr])), 4)
        print(f"  [Zero-Shot EN->EN Speech] frame_cos={_m(s2s_en_en,'frame_cos'):.3f} (vs wrong={_m(rand_en_base,'frame_cos'):.3f}) | mse={_m(s2s_en_en,'mse'):.3f} (wrong={_m(rand_en_base,'mse'):.3f}) | RT-ASR F1={np.mean(rt_en_en_f1)*100:.1f}%", flush=True)
        print(f"  [Zero-Shot ZH->ZH Speech] frame_cos={_m(s2s_zh_zh,'frame_cos'):.3f} (vs wrong={_m(rand_zh_base,'frame_cos'):.3f}) | mse={_m(s2s_zh_zh,'mse'):.3f} (wrong={_m(rand_zh_base,'mse'):.3f}) | RT-ASR F1={np.mean(rt_zh_zh_f1)*100:.1f}%", flush=True)
        print(f"  [Zero-Shot EN->ZH S2ST  ] frame_cos={_m(s2s_en_zh,'frame_cos'):.3f} (vs wrong={_m(rand_zh_base,'frame_cos'):.3f}) | mse={_m(s2s_en_zh,'mse'):.3f} | RT-ASR F1={np.mean(rt_en_zh_f1)*100:.1f}%", flush=True)
        print(f"  [Zero-Shot ZH->EN S2ST  ] frame_cos={_m(s2s_zh_en,'frame_cos'):.3f} (vs wrong={_m(rand_en_base,'frame_cos'):.3f}) | mse={_m(s2s_zh_en,'mse'):.3f} | RT-ASR F1={np.mean(rt_zh_en_f1)*100:.1f}%", flush=True)
        print("  --- Zero-Shot S2S Round-Trip Decoded Samples ---")
        for ex in s2s_examples[:5]:
            print(f"    SRC EN='{ex['en']}' | S2S(EN->EN)='{ex['zero_shot_EN_S2S_rt']}' | S2ST(EN->ZH)='{ex['zero_shot_EN2ZH_S2S_rt']}' (gold ZH='{ex['zh']}')", flush=True)

        # Also test Latency: First-Audio-Frame Time (TTFA) for Zero-Shot Speech -> Speech!
        m_probe = eval_set[0]["en_mel"].unsqueeze(0).to(dev)
        torch.cuda.synchronize(); t_lat = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pr_l = torch.cat([model.cue_vec(0), model.encode_audio(m_probe), model.cue_vec(1), model.cue_vec(3)], dim=1)
            h_l, _, _ = model.forward_embeds(pr_l, chunk_size=32)
            _ = model.aud_out(h_l[:, -1:, :])
        torch.cuda.synchronize()
        ttfa_ms = (time.perf_counter() - t_lat) * 1000.0
        print(f"  [Zero-Shot S2S First-Audio-Frame Latency (NO ASR/TTS pipeline!)]: {ttfa_ms:.1f} ms!", flush=True)

    summary = {
        "wall_s": round(time.time() - t0, 1),
        "steps": n_steps,
        "cross_lingual_hidden_align": align_table,
        "heldout_translation_char_f1": {"en2zh": round(float(np.mean(trans_f1_e2z)), 4), "zh2en": round(float(np.mean(trans_f1_z2e)), 4)},
        "trained_asr_char_f1": {"en": round(float(np.mean(asr_en_f1)), 4), "zh": round(float(np.mean(asr_zh_f1)), 4)},
        "trained_tts_mel": {"en_cos": _m(tts_en_sim, "frame_cos"), "en_mse": _m(tts_en_sim, "mse"), "zh_cos": _m(tts_zh_sim, "frame_cos"), "zh_mse": _m(tts_zh_sim, "mse")},
        "zero_shot_s2s_never_trained": {
            "en_to_en": {"frame_cos": _m(s2s_en_en, "frame_cos"), "wrong_cos": _m(rand_en_base, "frame_cos"), "mse": _m(s2s_en_en, "mse"), "wrong_mse": _m(rand_en_base, "mse"), "rt_asr_f1": round(float(np.mean(rt_en_en_f1)), 4)},
            "zh_to_zh": {"frame_cos": _m(s2s_zh_zh, "frame_cos"), "wrong_cos": _m(rand_zh_base, "frame_cos"), "mse": _m(s2s_zh_zh, "mse"), "wrong_mse": _m(rand_zh_base, "mse"), "rt_asr_f1": round(float(np.mean(rt_zh_zh_f1)), 4)},
            "en_to_zh_crosslingual": {"frame_cos": _m(s2s_en_zh, "frame_cos"), "wrong_cos": _m(rand_zh_base, "frame_cos"), "mse": _m(s2s_en_zh, "mse"), "rt_asr_f1": round(float(np.mean(rt_en_zh_f1)), 4)},
            "zh_to_en_crosslingual": {"frame_cos": _m(s2s_zh_en, "frame_cos"), "wrong_cos": _m(rand_en_base, "frame_cos"), "mse": _m(s2s_zh_en, "mse"), "rt_asr_f1": round(float(np.mean(rt_zh_en_f1)), 4)},
            "ttfa_ms": round(ttfa_ms, 2),
        },
        "translation_samples": trans_samples,
        "asr_samples": asr_examples,
        "zero_shot_s2s_samples": s2s_examples,
    }
    (out_dir / "results_p33_crossmodal_zero_shot_s2s.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P33 DONE -> wrote", out_dir / "results_p33_crossmodal_zero_shot_s2s.json", "===", flush=True)


if __name__ == "__main__":
    main()
