"""Chưng cất: NLLB-200 (thầy) dịch câu tiếng Anh sang 15 ngôn ngữ, ghi dạng {"en":..,"vi":..,...} như dữ liệu Gemini.
Chạy tiếp được: câu đã có trong data/synth/nllb-* sẽ bị bỏ qua. Lưu ý: NLLB-200 giấy phép CC-BY-NC 4.0."""
import argparse
import glob
import gzip
import hashlib
import json
import os
import time

from .common import LANGS

CODES = {"vi": "vie_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans", "th": "tha_Thai", "id": "ind_Latn",
         "es": "spa_Latn", "pt": "por_Latn", "fr": "fra_Latn", "de": "deu_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva",
         "ar": "arb_Arab", "tr": "tur_Latn", "it": "ita_Latn"}
MODEL = "facebook/nllb-200-distilled-600M"


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def done_set(synth):
    return {r["en"] for p in glob.glob(f"{synth}/nllb-*.jsonl.gz") for r in lines(p)}


def sources(raw, skip, limit):
    """Lấy câu EN (20-200 ký tự) từ OPUS train, thứ tự giả ngẫu nhiên nhưng cố định theo hash."""
    pool = {}
    for p in sorted(glob.glob(f"{raw}/en-*.train.jsonl.gz")):
        for i, r in enumerate(lines(p)):
            if i >= 20000:
                break
            s = " ".join(r["en"].split())
            if 20 <= len(s) <= 200 and s not in skip:
                pool[s] = hashlib.md5(s.encode()).hexdigest()
    return sorted(pool, key=pool.get)[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ct2", default="nllb-ct2")
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--max-rows", type=int, default=20000)
    a = ap.parse_args()
    import ctranslate2
    from transformers import AutoTokenizer

    t_end = time.time() + a.max_minutes * 60
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
    tr = ctranslate2.Translator(a.ct2, device="cpu", compute_type="int8", intra_threads=os.cpu_count() or 2)
    todo = sources(a.raw, done_set(a.synth), a.max_rows)
    n, t0 = 0, time.time()
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for i in range(0, len(todo), 16):
            if time.time() > t_end:
                break
            batch = todo[i:i + 16]
            src = [tok.convert_ids_to_tokens(tok.encode(s)) for s in batch]
            rows = [{"en": s} for s in batch]
            for lang in LANGS[1:]:
                res = tr.translate_batch(src, target_prefix=[[CODES[lang]]] * len(batch), beam_size=2,
                                         max_decoding_length=160, no_repeat_ngram_size=4, max_batch_size=16)
                for row, r in zip(rows, res):
                    ids = tok.convert_tokens_to_ids(r.hypotheses[0][1:])
                    row[lang] = tok.decode(ids, skip_special_tokens=True)
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += len(rows)
            print(f"{n}/{len(todo)} dòng, {n / (time.time() - t0) * 3600:.0f} dòng/giờ", flush=True)


if __name__ == "__main__":
    main()
