#!/usr/bin/env bash
# Kiểm tra điều kiện TRƯỚC khi cài torch (thất bại nhanh, chưa tốn phút nào).
# Tự động hoá chỉ chạy được khi đã có dữ liệu nền: phải chạy 01 Collect data rồi 02 Clean dataset MỘT LẦN ĐẦU (ai fork repo / huấn luyện trên máy khác cũng vậy).
set -uo pipefail
fail() { echo "::error::$1"; exit 1; }
has_asset() { gh release view "$1" --json assets -q '.assets[].name' 2>/dev/null | grep -qE "$2"; }

gh release view data-raw >/dev/null 2>&1 || fail "Chưa có release 'data-raw'. Hãy chạy workflow 01 Collect data MỘT LẦN trước (sau đó chạy 02 Clean dataset), rồi mới dùng 10 Auto."
has_asset data-raw '^en-.*\.train\.jsonl\.gz$' || fail "Release 'data-raw' chưa có dữ liệu train. Hãy chạy 01 Collect data cho xong rồi chạy 02 Clean dataset."
for f in train.npz valid.npz test.jsonl spm.model; do
  has_asset data-clean "^${f}$" || fail "Release 'data-clean' thiếu '${f}'. Hãy chạy 02 Clean dataset MỘT LẦN trước khi dùng 10 Auto (bước này tạo tokenizer và dữ liệu mã hoá)."
done

busy=$(gh run list --status in_progress --json workflowName,databaseId -q ".[] | select(.databaseId != ${GITHUB_RUN_ID:-0}) | .workflowName" 2>/dev/null | grep -E '^0[2-6] ' || true)
[ -z "$busy" ] || fail "Đang có workflow khác chạy trên cùng kho dữ liệu: ${busy//$'\n'/, }. Đợi chúng xong rồi chạy lại 10 Auto (tránh ghi đè checkpoint)."

[ -n "${GEMINI_API_KEY:-}" ] || echo "::warning::Chưa có secret GEMINI_API_KEY — đợt này bỏ qua bước Gemini (sinh dữ liệu) và dùng câu OPUS giữ riêng làm bộ test."
echo "Điều kiện đủ: có data-raw và data-clean."
