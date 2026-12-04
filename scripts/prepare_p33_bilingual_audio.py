#!/usr/bin/env python3
"""Prepare Compact Bilingual Parallel (`opus-100 en-zh`) + Continuous Cochlear Speech Dataset
(`Text -> Speech` & `Speech -> Text` paired 40-band log-mel spectrograms, ZERO `Speech -> Speech` pairs!)
for P33 Cross-Lingual + Zero-Shot Speech-to-Speech Generalization Experiment on Cluster!

Generates in `data/p33_crossmodal_align/`:
  1. `en_zh_parallel_train.txt` (~50,000 clean EN<->ZH parallel pairs from `Helsinki-NLP/opus-100`)
  2. `en_zh_parallel_test.json` (200 held-out test pairs from `opus-100` official test split)
  3. `speech_dataset.npz`       (1,800 bilingual utterances = 900 EN + 900 ZH paired with exact text,
                                 strictly split 1,500 train / 300 held-out test, encoded as 40-band
                                 log-mel spectrograms @ 16 kHz / 25 ms frames via `espeak-ng` + `librosa`)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

OUT_DIR = Path("data/p33_crossmodal_align")
CACHE_DIR = OUT_DIR / "_cache"


def synth_mel_one(item: tuple[int, str, str]) -> tuple[int, np.ndarray | None]:
    idx, lang, text = item
    voice = "en" if lang == "en" else "cmn"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["espeak-ng", "-v", voice, "-s", "160", "-w", wav_path, text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        y, sr = sf.read(wav_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        # Trim leading/trailing silence cleanly
        y, _ = librosa.effects.trim(y, top_db=28)
        if len(y) < 1600:
            return idx, None
        # 40-band cochlear log-mel spectrogram @ 40 Hz (hop=400 samples = 25ms, win=640 = 40ms)
        mel = librosa.feature.melspectrogram(y=y, sr=16000, n_fft=1024, hop_length=400, win_length=640, n_mels=40, fmin=80, fmax=7600)
        log_mel = np.log(np.maximum(mel, 1e-5)).T.astype(np.float32)  # (T_frames, 40)
        # Cap length to 120 frames (3.0s)
        log_mel = log_mel[:120]
        return idx, log_mel
    except Exception:
        return idx, None
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def is_clean_pair(en: str, zh: str) -> bool:
    if not (4 <= len(en) <= 140 and 2 <= len(zh) <= 80):
        return False
    if not any("a" <= c.lower() <= "z" for c in en):
        return False
    if not any("\u4e00" <= c <= "\u9fff" for c in zh):
        return False
    if any(bad in en for bad in ("http://", "https://", "==", "```", "\n")):
        return False
    if "\n" in zh:
        return False
    return True


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_pq = next(CACHE_DIR.rglob("*train*.parquet"))
    te_pq = next(CACHE_DIR.rglob("*test*.parquet"))

    raw_tr = pq.read_table(tr_pq)["translation"].to_pylist()
    raw_te = pq.read_table(te_pq)["translation"].to_pylist()

    # 1. Build 60,000 clean EN<->ZH parallel pairs for text alignment!
    clean_tr = []
    for item in raw_tr:
        en, zh = str(item["en"]).strip(), str(item["zh"]).strip()
        if is_clean_pair(en, zh):
            clean_tr.append((en, zh))
            if len(clean_tr) >= 60000:
                break

    clean_te = []
    for item in raw_te:
        en, zh = str(item["en"]).strip(), str(item["zh"]).strip()
        if is_clean_pair(en, zh):
            clean_te.append((en, zh))
            if len(clean_te) >= 250:
                break

    # Save bidirectional parallel training text
    lines = []
    for en, zh in clean_tr:
        lines.append(f"Translate EN to ZH: {en}\nZH: {zh}\n\n")
        lines.append(f"Translate ZH to EN: {zh}\nEN: {en}\n\n")
    (OUT_DIR / "en_zh_parallel_train.txt").write_text("".join(lines), encoding="utf-8")
    (OUT_DIR / "en_zh_parallel_test.json").write_text(json.dumps(clean_te, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Parallel Text] Saved {len(clean_tr):,} train pairs & {len(clean_te)} test pairs ({time.time()-t0:.1f}s)", flush=True)

    # 2. Build paired bilingual speech dataset (short clean phrases 4..36 chars so 25ms mel frames are crisp!)
    #    Include BOTH:
    #      - 750 short EN<->ZH translation pairs (1,500 utterances -> 650 train pairs + 100 STRICTLY HELD-OUT test pairs!)
    #      - Plus our 25 cross-lingual probe pairs (both EN & ZH audio!) in the HELD-OUT test set!
    short_tr = [(en, zh) for en, zh in clean_tr if 5 <= len(en) <= 38 and 2 <= len(zh) <= 18][:700]
    short_te = [(en, zh) for en, zh in clean_te if 5 <= len(en) <= 38 and 2 <= len(zh) <= 18][:100]

    # Add the 25 canonical concept pairs to test (for direct zero-shot S2S translation test!)
    probe_25 = [
        ("mathematics and algebra", "数学与代数"),
        ("classical physics and gravity", "经典物理与重力"),
        ("quantum mechanics", "量子力学"),
        ("computer science", "计算机科学"),
        ("biology and cells", "生物学与细胞"),
        ("chemistry and molecules", "化学与分子"),
        ("ancient China history", "中国古代历史"),
        ("the sun rises in the east", "太阳从东方升起"),
        ("water boils at hundred degrees", "水在一百度沸腾"),
        ("earth orbits the sun", "地球围绕太阳公转"),
        ("a small dog and a cat", "一只小狗和一只猫"),
        ("forest trees and mountains", "森林树木与高山"),
        ("ocean waves and blue sea", "海浪与蔚蓝大海"),
        ("music piano and violin", "音乐钢琴与小提琴"),
        ("hospital doctor and medicine", "医院医生与药物"),
        ("school teacher and student", "学校老师与学生"),
        ("economics and market", "经济学与市场"),
        ("law court and government", "法律法庭与政府"),
        ("football and basketball", "足球与篮球"),
        ("cooking food in kitchen", "在厨房烹饪食物"),
        ("train and airplane", "火车与飞机"),
        ("winter snow and cold", "冬天降雪与寒冷"),
        ("summer sun and rain", "夏天烈日与降雨"),
        ("electricity and magnetic field", "电力与磁场"),
        ("prime numbers and geometry", "质数与几何学"),
    ]
    short_te = probe_25 + short_te[:75]  # 100 strictly held-out bilingual test pairs!

    # Synthesize EN + ZH audio for all 700 train + 100 test pairs (= 1,600 utterances) in parallel!
    all_pairs = [("train", i, en, zh) for i, (en, zh) in enumerate(short_tr)] + [("test", i, en, zh) for i, (en, zh) in enumerate(short_te)]
    jobs = []
    for k, (sp, i, en, zh) in enumerate(all_pairs):
        jobs.append((2 * k, "en", en))
        jobs.append((2 * k + 1, "zh", zh))

    t1 = time.time()
    mels_raw: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, mel in ex.map(synth_mel_one, jobs):
            if mel is not None:
                mels_raw[idx] = mel

    # Normalize global log-mel mean/std across training utterances ONLY
    tr_stack = np.concatenate([mels_raw[2 * k] for k in range(len(short_tr)) if 2 * k in mels_raw] + [mels_raw[2 * k + 1] for k in range(len(short_tr)) if (2 * k + 1) in mels_raw], axis=0)
    mel_mean = tr_stack.mean(axis=0).astype(np.float32)
    mel_std = (tr_stack.std(axis=0) + 1e-4).astype(np.float32)

    records = []
    mel_arrays = []
    offsets = [0]
    for k, (sp, i, en, zh) in enumerate(all_pairs):
        if (2 * k) not in mels_raw or (2 * k + 1) not in mels_raw:
            continue
        m_en = ((mels_raw[2 * k] - mel_mean) / mel_std).astype(np.float16)
        m_zh = ((mels_raw[2 * k + 1] - mel_mean) / mel_std).astype(np.float16)
        en_off = offsets[-1]; mel_arrays.append(m_en); offsets.append(en_off + len(m_en))
        zh_off = offsets[-1]; mel_arrays.append(m_zh); offsets.append(zh_off + len(m_zh))
        records.append({
            "split": sp,
            "en": en,
            "zh": zh,
            "en_slice": [en_off, en_off + len(m_en)],
            "zh_slice": [zh_off, zh_off + len(m_zh)],
        })

    mel_cat = np.concatenate(mel_arrays, axis=0)  # (Total_frames, 40) fp16
    np.savez_compressed(OUT_DIR / "speech_mels.npz", mels=mel_cat, mel_mean=mel_mean, mel_std=mel_std)
    (OUT_DIR / "speech_meta.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    n_tr_p = sum(1 for r in records if r["split"] == "train")
    n_te_p = sum(1 for r in records if r["split"] == "test")
    print(
        f"[Bilingual Speech] Synthesized {n_tr_p} train + {n_te_p} held-out test bilingual pairs "
        f"({len(mel_cat):,} frames, {(OUT_DIR/'speech_mels.npz').stat().st_size/1e6:.2f} MB) in {time.time()-t1:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
