"""Chưng cất kiến thức: dùng Gemini (teacher) dịch câu tiếng Anh sang đủ 15 ngôn ngữ khác trong MỘT lượt gọi.
Đầu ra: mỗi dòng {"en":..., "vi":..., "ja":..., ...}. Chạy lại nhiều lần sẽ không dịch trùng câu cũ.
"""
import argparse
import glob
import gzip
import json
import os
import random
import re
import sys
import time

import requests

from .common import LANGS, NAMES, load_config, script_ratio

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
PROMPT = """You are a professional translator for short-video titles, captions and subtitles (casual social-media tone).
Translate EACH English sentence into ALL of these languages:
{langs}
Rules: natural, idiomatic phrasing a native speaker would actually write (never word-for-word); keep emojis, hashtags, @mentions, URLs, numbers, names and slang meaning intact; keep punctuation style; do not add explanations or romanization/transliteration;
write each language in its own native script (Japanese: kana+kanji; Korean: Hangul; Chinese: Simplified; Thai: Thai script; Hindi: Devanagari; Arabic: Modern Standard Arabic script; Russian: Cyrillic).
Return ONLY a JSON array with one object per sentence, same order. Each object has exactly these keys: en (the original English sentence copied unchanged), {codes}.
Sentences (JSON array):
{items}"""

NON_LATIN = {"ja", "ko", "zh", "th", "hi", "ar", "ru"}


def valid_translation(en, lang, txt):
    """Lọc bản dịch rõ ràng hỏng: rỗng, sai hệ chữ (vd 'ja' mà toàn chữ Latin), chép nguyên câu Anh, độ dài vô lý."""
    if not isinstance(txt, str) or not txt.strip():
        return False
    txt = txt.strip()
    if lang in NON_LATIN and script_ratio(txt, lang) < 0.5:
        return False
    if lang != "en" and len(en) >= 12 and txt.lower() == en.strip().lower() and lang in NON_LATIN:
        return False
    ratio = len(txt) / max(len(en), 1)
    lo, hi = (0.1, 4.0) if lang in ("ja", "zh", "ko", "th") else (0.3, 4.0)
    return lo <= ratio <= hi


def load_done(d, langs):
    """Câu EN coi là 'đã dịch' khi đã có dòng chứa ĐỦ các ngôn ngữ đang yêu cầu (chạy lại để bổ sung ngôn ngữ khác vẫn được)."""
    done = set()
    for p in glob.glob(f"{d}/*.jsonl*"):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if all(r.get(l) for l in langs):
                        done.add(r["en"])
                except Exception:
                    pass
    return done


def load_seeds(raw, custom, done):
    seeds = []
    if os.path.exists(custom):
        for line in open(custom, encoding="utf-8"):
            s = line.strip()
            if s and not s.startswith("#"):
                seeds.append(s)
    random.shuffle(seeds)
    pool = []
    for p in glob.glob(f"{raw}/en-*.train.jsonl.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 20000:
                    break
                s = json.loads(line)["en"].strip()
                if 20 <= len(s) <= 160:
                    pool.append(s)
    pool = list(dict.fromkeys(pool))
    random.shuffle(pool)
    return [s for s in seeds + pool if s not in done]


def ask(batch, model, key, langs_list, thinking="minimal", timeout=180):
    langs = ", ".join(f"{l} ({NAMES[l]})" for l in langs_list)
    gen = {"responseMimeType": "application/json", "temperature": 0.2, "maxOutputTokens": 16384}
    # ép đầu ra đúng khuôn JSON (mảng các object, mỗi ngôn ngữ một chuỗi) — giảm hẳn lỗi JSON hỏng
    gen["responseSchema"] = {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {l: {"type": "STRING"} for l in ["en"] + list(langs_list)},
        "required": ["en"] + list(langs_list)}}
    if thinking and thinking != "off":
        # tắt/giảm "suy nghĩ" của model — dịch thuần không cần, mà bật thì chậm và dễ timeout
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {"contents": [{"parts": [{"text": PROMPT.format(
                langs=langs, codes=", ".join(langs_list), items=json.dumps(batch, ensure_ascii=False))}]}],
            "generationConfig": gen}
    for attempt in range(5):
        t0 = time.time()
        try:
            r = requests.post(API.format(model=model), params={"key": key}, json=body, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            print(f"[warn] mạng/timeout sau {time.time() - t0:.0f}s ({type(e).__name__}), thử lại {attempt + 1}/5",
                  file=sys.stderr)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            try:
                parts = r.json()["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError):
                print(f"[warn] phản hồi rỗng/bị chặn: {r.text[:200]}", file=sys.stderr)
                time.sleep(3)
                continue
            txt = "".join(x.get("text", "") for x in parts if not x.get("thought"))
            txt = re.sub(r"^```(?:json)?|```$", "", txt.strip()).strip()
            try:
                # strict=False: cho phép ký tự điều khiển (xuống dòng/tab thô) nằm trong chuỗi — Gemini thỉnh thoảng trả vậy
                return json.loads(txt, strict=False)
            except json.JSONDecodeError as e:
                near = txt[max(0, e.pos - 50):e.pos + 30].replace("\n", "\\n")
                print(f"[warn] JSON lỗi ({e}) gần: …{near}…, thử lại {attempt + 1}/5", file=sys.stderr)
                time.sleep(3)
                continue
        if r.status_code == 400 and "schema" in r.text.lower() and "responseSchema" in gen:
            print("[warn] model không nhận responseSchema — bỏ tham số này và thử lại", file=sys.stderr)
            del gen["responseSchema"]
            continue
        if r.status_code == 400 and "thinking" in r.text.lower() and "thinkingConfig" in gen:
            print("[warn] model không nhận thinkingConfig — bỏ tham số này và thử lại", file=sys.stderr)
            del gen["thinkingConfig"]
            continue
        if r.status_code == 429 and "per day" in r.text.lower():
            print(f"Hết quota ngày của model '{model}' — dừng, dữ liệu đã sinh vẫn được giữ.\n"
                  f"Quota tính theo model và theo project, reset 0h giờ Thái Bình Dương (khoảng 15h giờ Việt Nam mùa đông). "
                  f"Đổi model khác hoặc chạy lại sau.\n{r.text[:300]}")
            raise SystemExit(0)
        if r.status_code == 404:
            raise SystemExit(f"Model '{model}' không dùng được (404) — đổi generate.model trong config/config.yml "
                             f"hoặc nhập ô 'model' khi chạy workflow.\n{r.text[:400]}")
        if r.status_code in (429, 500, 503):
            print(f"[warn] HTTP {r.status_code} sau {time.time() - t0:.0f}s, chờ rồi thử lại {attempt + 1}/5",
                  file=sys.stderr)
            time.sleep(15 * (attempt + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("quá số lần thử")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--custom", default="seeds/custom.txt")
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--rpm", type=int, default=None)
    ap.add_argument("--rows-per-request", type=int, default=None, help="số câu EN mỗi request (quota tính theo request)")
    ap.add_argument("--langs", default="", help="chỉ sinh các ngôn ngữ này, vd ja,ko,th (trống = cả 15). Dùng để dành một đợt cải thiện ngôn ngữ yếu")
    ap.add_argument("--config", default="config/config.yml")
    a = ap.parse_args()
    g = load_config(a.config)["generate"]
    model, rpm, per = a.model or g["model"], a.rpm or g["rpm"], a.rows_per_request or g["rows_per_request"]
    want = [x.strip() for x in a.langs.split(",") if x.strip()] or list(LANGS[1:])
    bad = [x for x in want if x not in LANGS[1:]]
    if bad:
        raise SystemExit(f"Ngôn ngữ không hợp lệ: {bad}. Hợp lệ: {LANGS[1:]}")
    print(f"Ngôn ngữ sinh: {', '.join(want)}")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Thiếu secret GEMINI_API_KEY")
    random.seed(time.time())
    seeds = load_seeds(a.raw, a.custom, load_done(a.synth, want) if os.path.isdir(a.synth) else set())
    print(f"{len(seeds)} câu seed chưa dịch")
    deadline, interval, written, fails = time.time() + a.max_minutes * 60, 60.0 / rpm, 0, 0
    rejected = {l: 0 for l in want}
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(seeds), per):
            if time.time() > deadline or written >= a.max_rows:
                break
            t0, batch = time.time(), seeds[i:i + per]
            try:
                res = ask(batch, model, key, want, g.get("thinking", "minimal"), g.get("timeout", 180))
                if not isinstance(res, list):
                    raise ValueError("phản hồi không phải mảng")
                if len(res) == len(batch):
                    pairs = list(zip(batch, res))
                else:
                    # sai số phần tử: ghép theo câu gốc model trả lại ("en"), câu nào thiếu sẽ được dịch ở lần chạy sau
                    norm = lambda x: " ".join(str(x).split()).lower()
                    got = {norm(r.get("en", "")): r for r in res if isinstance(r, dict)}
                    pairs = [(en, got[norm(en)]) for en in batch if norm(en) in got]
                    print(f"[warn] model trả {len(res)}/{len(batch)} phần tử — giữ {len(pairs)} câu ghép được", file=sys.stderr)
                    if not pairs:
                        raise ValueError("không ghép được câu nào")
                for en, r in pairs:
                    if not isinstance(r, dict):
                        continue
                    good = {l: r[l].strip() for l in want if valid_translation(en, l, r.get(l))}
                    for l in want:
                        if l not in good:
                            rejected[l] += 1
                    if good:  # giữ các ngôn ngữ đạt; ngôn ngữ hỏng bị bỏ riêng (lần sau câu này sẽ được dịch lại đủ)
                        f.write(json.dumps({"en": en, **good}, ensure_ascii=False) + "\n")
                        written += 1
                f.flush(); fails = 0
            except SystemExit:
                raise
            except Exception as e:
                print("[warn] bỏ qua batch:", e, file=sys.stderr)
                fails += 1
                if fails >= 5:
                    print("5 lỗi liên tiếp (thường là hết quota ngày) — dừng, giữ dữ liệu đã sinh.")
                    break
            time.sleep(max(0, interval - (time.time() - t0)))
            if (i // per) % 20 == 0:
                print(f"rows={written}  bị loại (sai hệ chữ/rỗng/độ dài): {  {k: v for k, v in rejected.items() if v} }")
    print("tổng:", written, "| bị loại theo ngôn ngữ:", {k: v for k, v in rejected.items() if v})


if __name__ == "__main__":
    main()
