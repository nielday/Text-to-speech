# Hướng dẫn làm TTS tiếng Việt với NeMo (giọng "Bích")

Tài liệu này thay cho cách làm cũ (tự code FastSpeech2) vốn **không chạy được** vì:
- Mã hoá chữ sai (`ord(c) % 256`) → mất hết chữ có dấu tiếng Việt.
- Không có alignment chữ↔âm thật (gán cứng duration = 1).
- Không có vocoder thật → các file `.wav` cũ chỉ là sóng sin tổng hợp tay, không phải giọng nói.

NeMo giải quyết cả 3 chỗ đó.

---

## Quy trình tổng quát

```
[Máy bạn]                              [Google Colab + GPU]
prepare_dataset.py  ──upload Drive──►  NeMo_Vietnamese_TTS.ipynb
   │                                      │
   ├─ wavs_22k/ (22kHz mono)              ├─ FastPitch  (chữ → mel)
   ├─ train_manifest.json                 ├─ HiFiGAN    (mel → giọng)
   ├─ val_manifest.json                   └─ Inference  (text → file .wav)
   └─ vn_vocab.txt
```

## Bước 1 — Tiền xử lý (đã chạy xong trên máy)

```bash
python prepare_dataset.py
```

Đã tạo ra:
- `wavs_22k/` — 1067 file WAV 22050Hz mono 16-bit (đổi từ 48kHz stereo).
- `train_manifest.json` — 958 dòng | `val_manifest.json` — 109 dòng.
- `vn_vocab.txt` — 115 ký tự tiếng Việt (đã chuẩn hoá NFC, chữ thường).

Tổng dữ liệu: ~141 phút giọng Bích — đủ để fine-tune.

> Chỉ cần chạy lại bước này nếu bạn đổi/ thêm dữ liệu audio hoặc text.

## Bước 2 — Upload lên Google Drive

Tạo thư mục `MyDrive/VoiceAI/` rồi upload vào đó:
- thư mục `wavs_22k/`
- `train_manifest.json`
- `val_manifest.json`
- `vn_vocab.txt`

(Upload `wavs_22k` ~ vài trăm MB; có thể nén zip rồi giải nén trong Colab cho nhanh.)

## Bước 3 — Train trên Colab

1. Mở `NeMo_Vietnamese_TTS.ipynb` bằng Google Colab.
2. **Runtime → Change runtime type → GPU**.
3. Chạy lần lượt từng cell theo hướng dẫn trong notebook:
   - Cài NeMo → **Restart session** → chạy tiếp.
   - Mount Drive, sửa đường dẫn `DATA_DIR` cho đúng.
   - Build tokenizer tiếng Việt, nạp FastPitch pretrained, train.
   - Dùng HiFiGAN để tổng hợp giọng thử.

## Lưu ý thực tế

- **Cài NeMo là bước hay lỗi nhất** (xung đột thư viện trên Colab). Nếu lỗi, copy log gửi lại để chỉnh phiên bản.
- Train FastPitch ~200 epoch trên T4 mất vài tiếng. Có thể giảm `max_epochs` để thử nghiệm trước.
- Dùng HiFiGAN tiếng Anh pretrained sẽ ra giọng tiếng Việt **đúng nội dung** ngay; muốn **giống âm sắc Bích nhất** thì fine-tune thêm HiFiGAN (ghi chú ở cuối notebook).
- Hết VRAM → giảm `batch_size` (16 → 8 → 4).

## Các file cũ (không dùng nữa)

`fastspeech2_advanced.py`, `final_*.py`, `*.pth`, `*_speech_*.wav`, `TTS_Training_Colab.ipynb`
là của cách làm cũ bị lỗi — giữ lại để tham khảo, **không dùng cho hướng NeMo**.
