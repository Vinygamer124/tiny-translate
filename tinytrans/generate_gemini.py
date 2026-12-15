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


class QuotaExhausted(Exception):
    """Model đã hết quota NGÀY (reset 0h giờ Thái Bình Dương ≈ 15h GMT+7 mùa đông)."""

    def __init__(self, model, detail=""):
        super().__init__(f"hết quota ngày của '{model}'")
        self.model, self.detail = model, detail


class ModelUnavailable(Exception):
    """Model không dùng được với key này (404)."""

    def __init__(self, model, detail=""):
        super().__init__(f"model '{model}' không dùng được (404)")
        self.model, self.detail = model, detail


def is_daily_quota(text):
    """429 do hết quota NGÀY (khác với 429 do vượt quota phút — cái này chỉ cần chờ rồi thử lại).
    Mã quota thật của Google là 'GenerateRequestsPerDayPerProjectPerModel…' (không có khoảng trắng) nên bỏ khoảng trắng/gạch rồi mới dò."""
    low = text.lower()
    t = re.sub(r"[\s_\-]+", "", low)
    if "perday" in t or "daily" in t:
        return True
    m = re.search(r'retrydelay"?\s*:\s*"?(\d+(?:\.\d+)?)s', low)
    return bool(m and float(m.group(1)) >= 1800)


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


def post_json(model, key, body, timeout=180):
    """POST tới Gemini, tự thử lại khi lỗi mạng/JSON/429 theo phút. Ném QuotaExhausted khi hết quota NGÀY, ModelUnavailable khi 404."""
    gen = body["generationConfig"]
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
        if r.status_code == 429 and is_daily_quota(r.text):
            raise QuotaExhausted(model, r.text[:300])
        if r.status_code == 404:
            raise ModelUnavailable(model, r.text[:400])
        if r.status_code in (429, 500, 503):
            print(f"[warn] HTTP {r.status_code} sau {time.time() - t0:.0f}s, chờ rồi thử lại {attempt + 1}/5",
                  file=sys.stderr)
            time.sleep(15 * (attempt + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("quá số lần thử")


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
    return post_json(model, key, body, timeout)


TEXT_PROMPT = """Write {n} different English sentences that real people write or say about: {topic}.
Mix lengths (5 to 35 words) and tones (casual, neutral, formal). Each sentence must be self-contained, natural and varied
(statements, questions, short exclamations); put numbers, names, emojis or hashtags in some of them. No translations, no numbering.
Return ONLY a JSON array of {n} strings."""


def ask_texts(model, key, topic, n, thinking="minimal", timeout=180):
    """Nhờ Gemini sinh n câu tiếng Anh đa dạng theo chủ đề (dùng làm văn bản test)."""
    gen = {"responseMimeType": "application/json", "temperature": 0.9, "maxOutputTokens": 8192,
           "responseSchema": {"type": "ARRAY", "items": {"type": "STRING"}}}
    if thinking and thinking != "off":
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {"contents": [{"parts": [{"text": TEXT_PROMPT.format(n=n, topic=topic)}]}], "generationConfig": gen}
    res = post_json(model, key, body, timeout)
    return [x.strip() for x in res if isinstance(x, str) and x.strip()] if isinstance(res, list) else []


def write_batch(f, batch, res, want, rejected):
    """Ghi các dòng hợp lệ của một batch vào file jsonl, trả về số dòng đã ghi."""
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
    n = 0
    for en, r in pairs:
        if not isinstance(r, dict):
            continue
        good = {l: r[l].strip() for l in want if valid_translation(en, l, r.get(l))}
        for l in want:
            if l not in good:
                rejected[l] += 1
        if good:  # giữ các ngôn ngữ đạt; ngôn ngữ hỏng bị bỏ riêng (lần sau câu này sẽ được dịch lại đủ)
            f.write(json.dumps({"en": en, **good}, ensure_ascii=False) + "\n")
            n += 1
    return n


class GeminiPool:
    """Luân phiên nhiều model (vd flash <-> flash-lite). Model nào hết quota NGÀY thì loại ra, model còn lại làm tiếp;
    hết cả hai thì dừng và báo để pipeline chuyển thời gian sang việc khác."""

    def __init__(self, models, key, g, want):
        self.key, self.g, self.want, self.last = key, g, want, None
        self.s = {m: {"ok": 0, "rows": 0, "exhausted": False, "dead": False, "fails": 0, "next_ok": 0.0} for m in models}

    def alive(self):
        return [m for m, x in self.s.items() if not x["exhausted"] and not x["dead"]]

    def pick(self):
        alive = self.alive()
        if not alive:
            return None
        alive.sort(key=lambda m: (self.s[m]["next_ok"], m == self.last))  # lượt sớm nhất trước; hoà thì đổi model
        return alive[0]

    def run(self, seeds, out_path, deadline, max_rows, per, rpm):
        interval, written, i, batches = 60.0 / rpm, 0, 0, 0
        rejected, stop, t_start = {l: 0 for l in self.want}, "hết câu seed", time.time()
        with open(out_path, "w", encoding="utf-8") as f:
            while i < len(seeds):
                if time.time() > deadline:
                    stop = "hết thời gian"; break
                if written >= max_rows:
                    stop = "đủ số dòng"; break
                m = self.pick()
                if m is None:
                    stop = "hết quota" if any(x["exhausted"] for x in self.s.values()) else "lỗi liên tiếp"; break
                wait = self.s[m]["next_ok"] - time.time()
                if wait > 0:
                    time.sleep(min(wait, max(0.0, deadline - time.time())))
                    if time.time() > deadline:
                        stop = "hết thời gian"; break
                t0, batch, st = time.time(), seeds[i:i + per], self.s[m]
                st["next_ok"], self.last = t0 + interval, m
                try:
                    res = ask(batch, m, self.key, self.want, self.g.get("thinking", "minimal"), self.g.get("timeout", 180))
                    n = write_batch(f, batch, res, self.want, rejected)
                    f.flush()
                    st["ok"] += 1; st["rows"] += n; st["fails"] = 0; written += n; i += per; batches += 1
                except QuotaExhausted as e:
                    st["exhausted"] = True
                    print(f"Hết quota ngày của '{m}' — chuyển sang model còn lại. {e.detail[:160]}")
                except ModelUnavailable as e:
                    st["dead"] = True
                    print(f"Model '{m}' không dùng được (404) — bỏ qua trong đợt này. {e.detail[:160]}")
                except Exception as e:
                    print(f"[warn] '{m}' bỏ qua batch: {e}", file=sys.stderr)
                    st["fails"] += 1; i += per
                    if st["fails"] >= 4:
                        st["dead"] = True
                        print(f"'{m}' lỗi liên tiếp {st['fails']} lần — tạm loại khỏi đợt này.")
                if batches and batches % 20 == 0:
                    print(f"rows={written}  " + "  ".join(f"{k}: {v['ok']} req/{v['rows']} dòng" for k, v in self.s.items()))
        return {"rows": written, "per_model": self.s, "stop": stop, "batches": batches, "rejected": rejected,
                "minutes": round((time.time() - t_start) / 60, 1)}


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
                written += write_batch(f, batch, res, want, rejected)
                f.flush(); fails = 0
            except QuotaExhausted as e:
                print(f"Hết quota ngày của model '{model}' — dừng, dữ liệu đã sinh vẫn được giữ.\n"
                      f"Quota tính theo model và theo project, reset 0h giờ Thái Bình Dương (khoảng 15h giờ Việt Nam mùa đông). "
                      f"Đổi model khác hoặc chạy lại sau.\n{e.detail}")
                break
            except ModelUnavailable as e:
                raise SystemExit(f"Model '{model}' không dùng được (404) — đổi generate.model trong config/config.yml "
                                 f"hoặc nhập ô 'model' khi chạy workflow.\n{e.detail}")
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
