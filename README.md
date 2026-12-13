# Tiny-Translate

Model dịch **siêu nhẹ, cố định 16 ngôn ngữ**, huấn luyện hoàn toàn bằng **GitHub Actions** (CPU) và xuất ra **ONNX int8** để chạy offline trên điện thoại.

**16 ngôn ngữ:** English · Tiếng Việt · 日本語 · 한국어 · 中文 · ไทย · Indonesia · Español · Português · Français · Deutsch · Русский · हिन्दी · العربية · Türkçe · Italiano
(thứ tự trong `tinytrans/common.py::LANGS` là hợp đồng với app — không đổi index.)

## Kiến trúc

| | |
|---|---|
| Mô hình | Transformer encoder-decoder, d=256, 5 enc + 3 dec, ~15M tham số (int8 ≈ 15–20 MB) |
| Đa ngôn ngữ | 1 model duy nhất; ngôn ngữ đích = token `<2vi>`, `<2ja>`… ở đầu câu nguồn |
| Tokenizer | 1 SentencePiece unigram 32k + byte-fallback chung cho 16 ngôn ngữ (giữ được emoji, hashtag) |
| Dữ liệu | OPUS-100 (en↔15 ngôn ngữ, nhiều phụ đề) + dữ liệu chưng cất từ Gemini theo đúng miền caption/tiêu đề video |
| Hướng dịch | Train đa hướng (en↔X, và X↔Y từ dữ liệu Gemini). Nếu thiếu X→Y: dịch qua en (pivot) |

## Pipeline (`.github/workflows/`)

```
01 collect-data → 02 clean-dataset → 04 train-model ⟲ (tự nối lượt) → 05 evaluate-model → 06 export-onnx
                         ↑
                  03 generate-data (Gemini, chạy khi muốn thêm dữ liệu)
```

Mọi trạng thái nằm trong **GitHub Releases** (không cần server): `data-raw`, `data-synth`, `data-clean`, `model-ckpt`, và `model-vYYYY.MM.DD-HHMM` (bản ONNX cuối).

## Thiết lập (1 lần)

1. Tạo repo **public** (runner public: 4 vCPU/16 GB, miễn phí; private chỉ 2 vCPU/7 GB) và push toàn bộ thư mục này.
2. *Settings → Actions → General → Workflow permissions* → **Read and write permissions**.
3. (Chỉ cho bước 03) *Settings → Secrets → Actions* → thêm `GEMINI_API_KEY`.
4. (Khuyên) Thêm các câu đúng miền app vào `seeds/custom.txt` — sẽ được dịch trước.

## Chạy

1. **Actions → 01 Collect data** → Run. Xong tự chạy **02 Clean dataset**.
2. (Tuỳ chọn, nên làm) **03 Generate data** — có thể chạy nhiều lần, mỗi lần nối thêm; rồi chạy lại **02**.
3. **04 Train model** → Run. Mỗi lượt ≤ ~5h20; tự dispatch lượt kế tiếp cho tới `total_steps`, rồi tự chạy **05 Evaluate**, đạt ngưỡng `min_chrf` thì tự chạy **06 Export ONNX**.
4. Tải `tiny-translate-int8.zip` ở tab **Releases**.

Muốn train lại từ đầu: chạy 04 với `reset = true`.

## Kỳ vọng thực tế (đọc kỹ)

- Runner GitHub **không có GPU**. Ước lượng thô: mỗi lượt 5h ≈ vài nghìn step; `total_steps: 40000` ≈ **10–15 lượt nối nhau (vài ngày)**. Xem `tok_s` trong log để tính chính xác, rồi chỉnh `total_steps`.
- Model ~15M tham số cho 16 ngôn ngữ sẽ **kém hẳn Gemini/NLLB**; tốt nhất ở câu ngắn, đời thường. Cải thiện chủ yếu nhờ **dữ liệu Gemini đúng miền** (bước 03) chứ không phải train lâu hơn.
- Muốn nhanh hơn: self-hosted runner có GPU hoặc GitHub larger runner (`runs-on:` trong `train-model.yml`).
- Muốn nhẹ hơn nữa: preset trong `config/config.yml` (d=192, ~9M).

## Dùng ONNX trên điện thoại

Zip gồm `encoder.int8.onnx`, `decoder.int8.onnx`, `spm.model`, `config.json`.
Quy trình (xem `tinytrans/infer_onnx.py`, ~30 dòng, dễ port sang Kotlin):

1. `ids = [tags[to]] + spm.encode(text) + [eos]`
2. `memory = encoder(src_ids = ids)`
3. Lặp greedy: `logits = decoder(tgt_ids = [bos, ...], memory, src_ids)` → argmax (cấm `pad/unk/bos/<2xx>`) cho tới `eos`.

Android: `onnxruntime-android` + SentencePiece (JNI hoặc cổng Kotlin). Bản đầu **chưa có KV-cache** (đủ nhanh với câu ngắn); thêm cache là bước tối ưu sau.

## Lưu ý pháp lý

- OPUS-100 gộp từ nhiều nguồn với giấy phép khác nhau — kiểm tra trước khi phát hành model thương mại.
- Dùng đầu ra Gemini để huấn luyện model: **đọc điều khoản Gemini API** (hạn chế dùng output để phát triển model cạnh tranh). Bước 03 là tuỳ chọn.

## Cấu trúc

```
config/config.yml        siêu tham số (dữ liệu, model, train, Gemini)
scripts/release.sh       dùng GitHub Releases làm kho lưu
seeds/custom.txt         câu seed đúng miền của app
tinytrans/               common · collect · clean · generate_gemini · model · train · evaluate · export_onnx · infer_onnx
```

Chưa kiểm thử end-to-end trên runner thật: lần chạy đầu hãy chạy từng workflow thủ công, xem log rồi mới bật chế độ tự nối.
