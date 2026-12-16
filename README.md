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
01 collect-data → 02 clean-dataset → 04 train-model ⟲ (tự nối lượt) → 05 evaluate-model → 06 export-onnx → 08 benchmark-onnx
                                                  └──── 07 translate-samples (PNG để xem bằng mắt, chạy lúc nào cũng được)
                         ↑
                  03 generate-data (Gemini, chạy khi muốn thêm dữ liệu)

09 cleanup-runs (dọn lịch sử chạy workflow cho gọn, không đụng Releases)
10 auto (TỰ ĐỘNG HOÀN TOÀN: gộp 03→02→04→benchmark→tinh chỉnh→test→báo cáo, tự quyết xuất ONNX)
```

Mọi trạng thái nằm trong **GitHub Releases** (không cần server): `data-raw`, `data-synth`, `data-clean`, `model-ckpt`, và `model-vYYYY.MM.DD-HHMM` (bản ONNX cuối).

## Thiết lập (1 lần)

1. Tạo repo **public** (runner public: 4 vCPU/16 GB, miễn phí; private chỉ 2 vCPU/7 GB) và push toàn bộ thư mục này.
2. *Settings → Actions → General → Workflow permissions* → **Read and write permissions**.
3. (Chỉ cho bước 03) *Settings → Secrets → Actions* → thêm `GEMINI_API_KEY`.
4. (Khuyên) Thêm các câu đúng miền app vào `seeds/custom.txt` — sẽ được dịch trước.

## Chạy

1. **Actions → 01 Collect data** → Run. Xong tự chạy **02 Clean dataset**.
2. (Tuỳ chọn, nên làm) **03 Generate data** (chọn model `gemini-3.5-flash-lite` / `gemini-3.5-flash` hoặc gõ tên khác ở `model_custom`) — có thể chạy nhiều lần, mỗi lần nối thêm; rồi chạy lại **02**.
3. **04 Train model** → Run. Mỗi lượt ≤ ~5h20; tự dispatch lượt kế tiếp cho tới `total_steps`, rồi tự chạy **05 Evaluate**, đạt ngưỡng `min_chrf` thì tự chạy **06 Export ONNX**.
4. Tải `tiny-translate-int8.zip` ở tab **Releases**.
5. **07 Translate samples** (chạy được bất cứ lúc nào, kể cả khi mới train dở): dịch file `.txt` nhiều cặp ngôn ngữ rồi vẽ ảnh PNG để bạn đọc bằng mắt (tải ở mục *Artifacts* của lần chạy).
   Sửa `samples/pairs.txt` hoặc thêm file mới trong repo; mỗi dòng `en>vi: câu`, thêm bản tham chiếu sau ` || `, hoặc `en>*: câu` để dịch ra cả 15 ngôn ngữ còn lại.
   **Nhập tay:** điền văn bản vào ô `text` (nhiều câu ngăn cách bằng `|`), chọn `src_lang` và `tgt_lang` (`all` = cả 15 ngôn ngữ còn lại) — kết quả hiện ngay ở tab **Summary** của lần chạy; bỏ chọn `png` để chạy nhanh hơn. Ô `text` trống thì dịch theo file như cũ.
   Chọn `source = checkpoint` (model PyTorch đang train) hoặc `onnx` (bản đã export).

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

Android: `onnxruntime-android` + SentencePiece (JNI hoặc cổng Kotlin). Bản export mặc định có **KV-cache**: `encoder_kv.onnx` (tính cross K/V một lần) + `decoder_kv.onnx` (mỗi bước chỉ xử lý 1 token, nhận/trả cache `past_k_i/past_v_i → new_k_i/new_v_i`; lượt đầu `past` có độ dài 0, `step` = vị trí token).
`export_report.json` ghi `kv_cache_ok`, chrF so với PyTorch và ms/câu của cả hai kiểu. Nếu KV không đạt kiểm tra, zip chính tự dùng bản cũ; `tiny-translate-int8-nocache.zip` luôn có sẵn làm dự phòng.

## Lưu ý pháp lý

- OPUS-100 gộp từ nhiều nguồn với giấy phép khác nhau — kiểm tra trước khi phát hành model thương mại.
- Dùng đầu ra Gemini để huấn luyện model: **đọc điều khoản Gemini API** (hạn chế dùng output để phát triển model cạnh tranh). Bước 03 là tuỳ chọn.

## Cấu trúc

```
config/config.yml        siêu tham số (dữ liệu, model, train, Gemini)
scripts/release.sh       dùng GitHub Releases làm kho lưu
seeds/custom.txt         câu seed đúng miền của app
samples/pairs.txt        ví dụ file cho workflow 07
tinytrans/               common · collect · clean · generate_gemini · model · train · evaluate · translate_file · export_onnx · infer_onnx
```

Chưa kiểm thử end-to-end trên runner thật: lần chạy đầu hãy chạy từng workflow thủ công, xem log rồi mới bật chế độ tự nối.

## 08 Benchmark ONNX (giả lập điện thoại)
Chạy sau **06 Export ONNX**. Tải các zip của release `model-v*` mới nhất (fp32, int8, int8-nocache), rồi đo ms/câu, tok/s, RAM đỉnh, thời gian nạp ở 3 hồ sơ máy (yếu / tầm trung / flagship, sửa ở `config/config.yml` → `bench.profiles`).
- Giả lập bằng cách **giới hạn số nhân CPU + số luồng ONNX Runtime**. Runner là x86 nên số ms đo được là thật nhưng chỉ dùng để so sánh tương đối; cột "Ước tính ĐT" = ms đo × hệ số `slowdown` **giả định**.
- Hiệu chỉnh: lấy artifact `bench_sentences.json`, đo cùng bộ câu trên điện thoại thật, rồi đặt `slowdown = ms_điện_thoại / ms_runner`.
- Kết quả: tab Summary của lần chạy + artifact `bench-<tag>` (`bench.md`, `bench.json`).

## Huấn luyện kết hợp đánh giá (workflow 04)
Bước 04 giờ tự làm cả ba việc, bạn không cần chạy riêng:
- **Đầu mỗi lượt:** kiểm tra tokenizer (round-trip, ký tự �, `<unk>`), từ vựng theo ngôn ngữ (token/ký tự, tỉ lệ byte-fallback) và nhãn đích (tin/tout lệch, EOS, thẻ ngôn ngữ, sai hệ chữ, câu chép nguyên). Cảnh báo in ra log và tab Summary.
- **Mỗi 2000 step (`train.eval_every`) và cuối mỗi lượt:** teacher-forcing loss/acc theo ngôn ngữ đích, rồi dịch thử 30 hướng bằng trọng số EMA: chrF, BLEU, tỉ lệ lặp, cụt (không EOS), sai hệ chữ, ký tự �, bảng cân bằng en→X vs X→en.
- **Log chi tiết:** mỗi 50 step có `loss, lr, gnorm, tok_s, step_s, eta_h, tgt_en_share`; mỗi 500 step có `lang_loss` (loss từng ngôn ngữ đích) và `lang_seq_share`. Tải file ở Artifacts (`train-logs-*`): `train_log.jsonl`, `eval_history.jsonl`, `eval_latest.md`, `data_checks.json`.
- **Cân bằng:** `train.en_to_x_prob` (tỉ lệ mẫu en→X), `train.focus_langs` + `focus_boost` (lấy mẫu nhiều hơn các ngôn ngữ yếu). Chạy 09 Diagnose để chạy 5 kiểm tra bất cứ lúc nào (kể cả khi chưa có checkpoint).
- Đo chrF cho ja/zh/th dùng **chrF thuần** (không n-gram từ) vì các ngôn ngữ này không có khoảng trắng; chrF++ sẽ lệch hẳn so với BLEU.

## Gemini: dành một đợt cho ngôn ngữ yếu
Workflow 03 có ô `langs` (vd `ja,ko,th,zh`): chỉ sinh các ngôn ngữ đó (nhiều câu hơn/ngày, prompt gọn hơn). Mọi bản dịch bị lọc: rỗng, sai hệ chữ, chép nguyên câu Anh, độ dài vô lý. Số bị loại theo từng ngôn ngữ in ra log.

## 05 Evaluate: đo thêm hướng X→Y (tuỳ chọn)
Mặc định 05 chỉ đo en↔X vì tập test OPUS chỉ có cặp qua tiếng Anh. Ô `cross` bật đo X→Y (vd vi→ja): `sample` = 8 ngôn ngữ (56 hướng), `all` = 15 ngôn ngữ (210 hướng, lâu hơn nhiều); `cross_n` = số câu mỗi hướng. Đáp án lấy từ các dòng Gemini bị giữ riêng khỏi train (md5(en) % 100 == 0, ~1% số dòng), nên là đáp án do Gemini dịch và mẫu nhỏ. Điểm X→Y không tính vào `avg_chrf` / ngưỡng `min_chrf`.

## 06 Export ONNX: bản đầy đủ + nhiều bản lượng tử hoá
Ô `variants` chọn các bản: `fp32` (đầy đủ, luôn có), `fp16`, `int8` (per-tensor), `int8pc` (per-channel), `uint8`, `int4` (weight-only, thử nghiệm); `all` = tất cả. Mỗi bản có cả đồ thị KV-cache và bản cũ không cache.
- Mỗi bản được so với PyTorch bằng **teacher forcing**: % vị trí token top-1 của ONNX trùng PyTorch + độ lệch logit (ổn định hơn việc so câu dịch greedy, vốn dễ lệch khi hai token có logit gần bằng nhau ở model còn non). Bản không đạt ngưỡng chỉ bị đánh dấu ⚠️, **không làm dừng cả lần export**; chỉ dừng khi chính fp32 hỏng thật (<90% khớp).
- Release gồm `tiny-translate-<bản>.zip` cho từng bản dùng được, `-nocache` dự phòng cho fp32/int8, và `export_report.json`. Bảng so sánh nằm ở tab Summary và `RELEASE.md`.
- Workflow 08 Benchmark có ô `only` để chọn bản cần đo (vd `fp32,int8,int4`).

## 09 Cleanup runs: dọn lịch sử workflow
Xoá các lượt chạy cũ (kèm artifact) để trang Actions gọn lại. Ô `keep` = số lượt mới nhất giữ lại cho **mỗi** workflow (mặc định 3), `older_than_days` = chỉ xoá lượt cũ hơn X ngày (0 = bỏ qua tuổi). Mặc định `dry_run` đang **bật** (chỉ liệt kê): xem log đúng ý rồi chạy lại và bỏ tick để xoá thật. Chỉ xoá lượt đã kết thúc, nên không ảnh hưởng lượt train đang chạy; Releases (`data-*`, `model-ckpt`, `model-v*`) không bị động tới.

## 10 Auto — tự động hoàn toàn
Chọn **một con số duy nhất**: tổng số phút của đợt (90 / 120 / 320 / 360). Máy tự làm hết, mỗi đợt gồm 7 bước (thời gian KHÔNG cố định, tính theo số đo thực tế ở các đợt trước):

| # | Bước | Máy tự quyết |
|---|---|---|
| 1 | Gemini | luân phiên `gemini-3.5-flash` ↔ `flash-lite`; model nào hết quota ngày thì loại, hết cả hai thì **dừng ngay và nhường thời gian cho huấn luyện**; ghi nhớ giờ reset (0h giờ Thái Bình Dương = 15h GMT+7 mùa đông) và **tự dùng lại** khi qua giờ đó (kể cả giữa một đợt dài) |
| 2 | Clean | chỉ chạy khi có đủ dữ liệu Gemini mới; luôn giữ tokenizer cũ (`--reuse-spm`) |
| 3 | Huấn luyện | không có số step cố định: chạy tới giờ phần đuôi bắt đầu; tự chỉnh ngôn ngữ ưu tiên và tỉ lệ en→X; khi bão hoà thì đợt sau tự hạ dần learning rate (cooldown) |
| 4 | Benchmark điện thoại yếu / trung bình / mạnh | bản **đầy đủ fp32 bằng PyTorch, không ONNX**; điểm liên tục 0-100 (độ trễ + RAM), khác cách đạt/không đạt của 08 |
| 5 | Tinh chỉnh | chọn phương án (fp16 / int8 / int8 theo kênh / int4) cân bằng **kích thước – tốc độ – chất lượng** |
| 6 | Test | 200 văn bản do Gemini sinh × 15 ngôn ngữ, hai chiều (en→X, X→en, khứ hồi); bộ test được lưu để các đợt so sánh được với nhau |
| 7 | Báo cáo PDF | biểu đồ so sánh với các lần huấn luyện trước (loss, chrF, từng ngôn ngữ, thời gian, Gemini, điện thoại, Pareto, cổng xuất ONNX) |

Giữa bước 6 và 7: **chỉ khi chất lượng "xuất sắc" và cân bằng kích thước/tốc độ đạt** thì mới thật sự chạy xuất ONNX và tạo release `model-v…`; lý do được ghi trong báo cáo. Nếu bão hoà ở mức "tốt" (đã thử cooldown) thì xuất bản tốt nhất hiện có.

**Điều kiện:** phải chạy **01 Collect data** rồi **02 Clean dataset** một lần đầu (workflow tự dừng với thông báo rõ nếu thiếu — áp dụng cả khi người khác fork và huấn luyện trên máy của họ). Cần secret `GEMINI_API_KEY` để dùng bước 1 và 6 đầy đủ (thiếu thì tự bỏ Gemini). Báo cáo PDF nằm ở release `auto-state` (`report-latest.pdf`) và trong Artifacts của lần chạy.

Mọi ngưỡng (chất lượng "tốt/xuất sắc", ngân sách ms/RAM/dung lượng, hệ số máy yếu…) nằm ở `config/config.yml` → `auto:`; đó là **giá trị khởi đầu**, hãy xem báo cáo của 1-2 đợt đầu rồi chỉnh.

## 07: Gemini chấm, sửa và đưa vào huấn luyện
Ô `review` của workflow 07: `off` · `review` (chỉ xem) · `save` (mặc định, lưu bản sửa) · `save_and_clean` (lưu rồi chạy 02). Cần secret `GEMINI_API_KEY`.
- Mỗi bản dịch được kiểm tra bằng luật (rỗng, lặp token, sai hệ chữ, chép nguyên) rồi Gemini chấm 1-5. Điểm ≤ `review.fix_max_score` thì lấy bản sửa + câu biến thể.
- Bản sửa lưu thành `fix-*.jsonl.gz` trong release `data-synth`; bước 02 luôn đưa vào train và lặp `data.fix_repeat` lần.
- Sau đó chạy 04 để train tiếp (nếu đã đủ `total_steps` thì nhập số lớn hơn). Pipeline 10 tự chạy lại 02 khi thấy file `fix-*` chưa đưa vào train.
- **Vòng tự động:** `save` / `save_and_clean` còn đẩy câu đã dịch vào release `review-queue`. Mỗi đợt của 10 Auto dịch lại tối đa `review.auto_max_items` câu bằng checkpoint hiện tại, Gemini chấm, câu còn kém được sửa, rồi clean và train tiếp. Muốn bỏ hàng đợi thì xoá release `review-queue`.
- **Đánh giá công bằng:** câu đã đưa vào train thì model có thể học thuộc. Giữ một file test riêng chạy với `review = review`, đừng bao giờ `save`.
