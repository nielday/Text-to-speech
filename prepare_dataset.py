# -*- coding: utf-8 -*-
"""
Chuẩn bị dữ liệu cho NeMo TTS (FastPitch + HiFiGAN) - giọng tiếng Việt "Bích".

Việc script này làm:
  1) Đọc train_metadata.csv / val_metadata.csv
  2) Chuẩn hoá text tiếng Việt (NFC, lowercase, làm sạch dấu câu lạ)
  3) Resample audio 48kHz stereo -> 22.05kHz mono 16-bit (chỉ dùng scipy)
  4) Ghi manifest .json đúng định dạng NeMo
  5) Ghi vn_vocab.txt (bộ ký tự cho tokenizer)

Chạy:  python prepare_dataset.py
Đầu ra:  wavs_22k/ , train_manifest.json , val_manifest.json , vn_vocab.txt
Sau đó upload 3 thứ này (folder wavs_22k + 2 manifest + vocab) lên Google Drive để train trên Colab.
"""
import os
import re
import json
import glob
import wave
import unicodedata
import collections

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_SR = 48000
DST_SR = 22050
OUT_WAV_DIR = os.path.join(ROOT, "wavs_22k")

# Map dấu câu "đẹp" -> ASCII đơn giản để tokenizer gọn hơn
PUNCT_MAP = {
    "‘": "'", "’": "'",          # ‘ ’ -> '
    "“": '"', "”": '"',          # “ ” -> "
    "–": "-", "—": "-",          # – — -> -
    "…": "...",                        # … -> ...
    " ": " ",                          # non-breaking space -> space
}


def normalize_text(text: str) -> str:
    """Chuẩn hoá text tiếng Việt cho char-tokenizer."""
    if not isinstance(text, str):
        return ""
    # 1) Hợp nhất dấu tổ hợp -> dạng tổ hợp sẵn (NFC)
    text = unicodedata.normalize("NFC", text)
    # 2) Đổi dấu câu lạ về dạng đơn giản
    for k, v in PUNCT_MAP.items():
        text = text.replace(k, v)
    # 3) Về chữ thường (giọng đọc không phân biệt hoa/thường)
    text = text.lower()
    # 4) Gộp nhiều khoảng trắng thành một, bỏ trắng đầu/cuối
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resample_to_22k_mono(src_path: str, dst_path: str) -> float:
    """Đọc wav 48k stereo, đổi sang 22.05k mono 16-bit. Trả về độ dài (giây)."""
    sr, data = wavfile.read(src_path)

    # -> float32 trong [-1, 1]
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    else:
        x = data.astype(np.float32)

    # stereo -> mono (trung bình 2 kênh)
    if x.ndim == 2:
        x = x.mean(axis=1)

    # resample theo tỉ lệ sr -> DST_SR
    if sr != DST_SR:
        from math import gcd
        g = gcd(sr, DST_SR)
        up, down = DST_SR // g, sr // g
        x = resample_poly(x, up, down)

    # chống clip rồi đưa về int16
    peak = np.max(np.abs(x)) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    x_i16 = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)

    wavfile.write(dst_path, DST_SR, x_i16)
    return len(x_i16) / DST_SR


def build_split(csv_path: str, manifest_path: str, vocab_counter: collections.Counter):
    df = pd.read_csv(csv_path, sep="|")
    n_ok, n_skip = 0, 0
    durations = []
    with open(manifest_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            rel = str(row["audio_path"]).strip()          # vd: train_data/audio1-Bich.wav
            src = os.path.join(ROOT, rel)
            if not os.path.exists(src):
                n_skip += 1
                continue

            name = os.path.basename(rel)                  # audio1-Bich.wav
            dst = os.path.join(OUT_WAV_DIR, name)
            try:
                dur = resample_to_22k_mono(src, dst)
            except Exception as e:
                print(f"  [bo qua] {name}: {e}")
                n_skip += 1
                continue

            text = normalize_text(row["text"])
            if not text:
                n_skip += 1
                continue
            vocab_counter.update(text)
            durations.append(dur)

            # audio_filepath ghi tương đối tới folder wavs_22k.
            # Trên Colab ta sẽ thay prefix bằng đường dẫn tuyệt đối (xem notebook).
            entry = {
                "audio_filepath": f"wavs_22k/{name}",
                "text": text,
                "duration": round(dur, 3),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n_ok += 1

    total_min = sum(durations) / 60.0 if durations else 0.0
    print(f"  -> {manifest_path}: {n_ok} dong (bo qua {n_skip}) | tong {total_min:.1f} phut")
    return n_ok


def main():
    os.makedirs(OUT_WAV_DIR, exist_ok=True)
    vocab = collections.Counter()

    print("=== 1) TRAIN ===")
    build_split(os.path.join(ROOT, "train_metadata.csv"),
                os.path.join(ROOT, "train_manifest.json"), vocab)

    print("=== 2) VAL ===")
    build_split(os.path.join(ROOT, "val_metadata.csv"),
                os.path.join(ROOT, "val_manifest.json"), vocab)

    # Ghi vocab: mỗi ký tự 1 dòng, sắp xếp ổn định (loại bỏ ký tự khoảng trắng vì NeMo xử lý riêng)
    chars = sorted(c for c in vocab.keys() if c != " ")
    with open(os.path.join(ROOT, "vn_vocab.txt"), "w", encoding="utf-8") as f:
        for c in chars:
            f.write(c + "\n")
    print(f"=== 3) VOCAB === {len(chars)} ky tu -> vn_vocab.txt")
    print("Done. Upload len Drive:  wavs_22k/ , train_manifest.json , val_manifest.json , vn_vocab.txt")


if __name__ == "__main__":
    main()
