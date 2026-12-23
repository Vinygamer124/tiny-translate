"""Làm sạch dữ liệu thô + dữ liệu Gemini, huấn luyện SentencePiece dùng chung, mã hoá ra .npz.

Đầu ra (--out):  train.npz  valid.npz  test.jsonl  spm.model  spm.vocab  stats.json
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re
import unicodedata
from array import array
from collections import Counter

import numpy as np
import sentencepiece as spm

from .common import LANGS, WIDE, load_config, script_ratio, tag

URL = re.compile(r"https?://|www\.|\S+@\S+\.\S+")
CTRL = re.compile(r"[\u0000-\u001f\u007f-\u009f\u200b\u200e\u200f\u2028-\u202e\ufeff]")
LEAD = re.compile(r"^[\-–—•\s\u200c\u200d]+")
PUNCT = re.compile(r"[\W_]+")


def norm(t):
    t = unicodedata.normalize("NFKC", t)
    t = CTRL.sub(" ", t)
    t = LEAD.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


WORD = re.compile(r"[^\W\d_]{4,}")
LATIN_TOK = re.compile(r"[#@]?[A-Za-z][A-Za-z0-9_]*")
NONLATIN = {"ja", "ko", "zh", "th", "hi", "ar", "ru"}


def strip_names(text, src):
    """Bỏ khỏi câu đích (chữ không-Latin) các token Latin HỢP LỆ: tên riêng/thương hiệu/viết tắt/hashtag/@mention/từ mượn
    như TV, TikTok, iPhone, #fyp, USB. Hợp lệ = ngắn (<=3 chữ), có chữ số, có chữ HOA (không phải chỉ chữ đầu câu), hoặc bắt đầu bằng # @.
    Từ thường viết thường dài >= 4 chữ (simple, silence, laugh) KHÔNG được bỏ -> vẫn tính là lẫn từ Anh."""
    src_l = src.lower()
    def keep(m):
        t = m.group(0)
        core = t.lstrip("#@")
        if t[0] in "#@" or len(core) <= 3 or any(ch.isdigit() for ch in core):
            return " "
        if any(ch.isupper() for ch in core) and (m.start() > 0 or core.lower() in src_l):
            return " "
        return t
    return LATIN_TOK.sub(keep, text)


def leaks_english(en_text, x_text, lx, c):
    """Bản dịch Latin còn dính nguyên từ tiếng Anh thường (vd 'me hace laugh'): >= leak_min_words từ viết thường dài >= 4
    trùng với câu Anh và chiếm >= leak_ratio số từ dài của câu đích. Tên riêng (viết hoa: Netflix, Spotify) không tính."""
    if lx in NONLATIN or lx == "en" or not c.get("leak_min_words"):
        return False
    xw = WORD.findall(x_text)
    if not xw:
        return False
    ew = {w for w in WORD.findall(en_text) if w == w.lower()}
    shared = sum(1 for w in xw if w == w.lower() and w in ew)
    return shared >= c["leak_min_words"] and shared / len(xw) >= c.get("leak_ratio", 0.5)


def ok(a, la, b, lb, c):
    if PUNCT.sub("", a.lower()) == PUNCT.sub("", b.lower()):  # chép nguyên văn
        return False
    for t, l, o in ((a, la, b), (b, lb, a)):
        if not (c["min_chars"] <= len(t) <= c["max_chars"]):
            return False
        if URL.search(t):
            return False
        if sum(ch.isdigit() for ch in t) > 0.5 * len(t):
            return False
        need = c.get("min_script_ratio_nonlatin", c["min_script_ratio"]) if l in NONLATIN else c["min_script_ratio"]
        if script_ratio(strip_names(t, o) if l in NONLATIN else t, l) < need:
            return False
    if la == "en" and leaks_english(a, b, lb, c):
        return False
    if lb == "en" and leaks_english(b, a, la, c):
        return False
    lo, hi = (0.12, 6.0) if (la in WIDE or lb in WIDE) else (0.4, 2.5)
    return lo <= len(a) / len(b) <= hi


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def raw_pairs(raw, split):
    for x in LANGS[1:]:
        p = f"{raw}/en-{x}.{split}.jsonl.gz"
        if os.path.exists(p):
            for r in read_gz(p):
                yield "en", x, r["en"], r["x"]


def synth_rows(d, fix=False):
    """fix=False: dữ liệu bước 03; fix=True: bản sửa từ workflow 07 (file fix-*)."""
    for p in sorted(glob.glob(f"{d}/*.jsonl*")):
        if os.path.basename(p).startswith("fix-") != fix:
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass


def synth_pairs(rows, k, rng):
    for r in rows:
        have = [l for l in LANGS if r.get(l)]
        if "en" in have:
            for l in have:
                if l != "en":
                    yield "en", l, r["en"], r[l]
        others = [l for l in have if l != "en"]
        for _ in range(k):
            if len(others) >= 2:
                a, b = rng.sample(others, 2)
                yield a, b, r[a], r[b]


def collect(pairs, c, seen, held=None):
    out = []
    for la, lb, a, b in pairs:
        a, b = norm(a), norm(b)
        if not ok(a, la, b, lb, c):
            continue
        if held is not None and (a.lower() in held or b.lower() in held):
            continue
        h = hashlib.md5(f"{la}|{lb}|{a}|{b}".lower().encode()).digest()
        if h in seen:
            continue
        seen.add(h)
        out.append((la, lb, a, b))
    return out


def train_spm(train, cfg, out):
    t = cfg["tokenizer"]
    per = {l: [] for l in LANGS}
    cap = t["sample_sentences_per_lang"]
    for la, lb, a, b in train:  # train đã được shuffle
        if len(per[la]) < cap:
            per[la].append(a)
        if len(per[lb]) < cap:
            per[lb].append(b)
    txt = f"{out}/spm_train.txt"
    with open(txt, "w", encoding="utf-8") as f:
        for l in LANGS:
            f.write("\n".join(per[l]) + "\n")
    spm.SentencePieceTrainer.train(
        input=txt, model_prefix=f"{out}/spm", vocab_size=t["vocab_size"], model_type="unigram",
        character_coverage=t["character_coverage"], byte_fallback=True, split_digits=True,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=[tag(l) for l in LANGS],
        hard_vocab_limit=False, input_sentence_size=3_000_000, shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 2)
    os.remove(txt)


def encode_set(pairs, sp, max_len, path):
    A, B, la_, lb_, AL, BL = array("H"), array("H"), array("I"), array("I"), array("B"), array("B")
    kept = 0
    for i in range(0, len(pairs), 100_000):
        ch = pairs[i:i + 100_000]
        ea = sp.encode([p[2] for p in ch])
        eb = sp.encode([p[3] for p in ch])
        for p, x, y in zip(ch, ea, eb):
            if not (1 <= len(x) <= max_len - 2 and 1 <= len(y) <= max_len - 2):
                continue
            A.extend(x); B.extend(y); la_.append(len(x)); lb_.append(len(y))
            AL.append(LANGS.index(p[0])); BL.append(LANGS.index(p[1])); kept += 1
    off = lambda L: np.concatenate([[0], np.cumsum(np.frombuffer(L, dtype=np.uint32))]).astype(np.int64) \
        if len(L) else np.zeros(1, np.int64)
    np.savez(path, a_ids=np.frombuffer(A, dtype=np.uint16), a_off=off(la_),
             b_ids=np.frombuffer(B, dtype=np.uint16), b_off=off(lb_),
             a_lang=np.frombuffer(AL, dtype=np.uint8), b_lang=np.frombuffer(BL, dtype=np.uint8))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--config", default="config/config.yml")
    ap.add_argument("--reuse-spm", action="store_true",
                    help="giữ nguyên spm.model đã có trong --out (bắt buộc nếu muốn train tiếp checkpoint cũ)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    c, rng = cfg["clean"], random.Random(1)
    os.makedirs(a.out, exist_ok=True)
    seen, held = set(), set()

    # 1) test -> valid (để loại câu trùng khỏi train)
    test = collect(raw_pairs(a.raw, "test"), c, seen)
    cap = cfg["data"]["eval_per_direction"]
    cnt, test_cut = Counter(), []
    for p in test:
        k = p[1]
        if cnt[k] < cap:
            cnt[k] += 1
            test_cut.append(p)
    valid = collect(raw_pairs(a.raw, "validation"), c, seen)
    for p in test_cut + valid:
        held.add(p[2].lower()); held.add(p[3].lower())

    # 2) Gemini: 1% số dòng (theo hash câu en) vào valid, còn lại vào train
    rows = list(synth_rows(a.synth))
    is_valid = lambda r: int(hashlib.md5(r.get("en", "").encode()).hexdigest(), 16) % 100 == 0
    s_valid_rows = [r for r in rows if is_valid(r)]
    s_train_rows = [r for r in rows if not is_valid(r)]
    valid += collect(synth_pairs(s_valid_rows, 1, rng), c, seen)
    for p in valid:
        held.add(p[2].lower()); held.add(p[3].lower())

    # 3) train
    train = collect(raw_pairs(a.raw, "train"), c, seen, held)
    train += collect(synth_pairs(s_train_rows, cfg["data"]["synthetic_cross_pairs_per_row"], rng), c, seen, held)
    # bản sửa từ workflow 07: luôn vào train (không vào valid), lặp lại để không bị chìm giữa dữ liệu lớn.
    # Sửa cùng một câu nhiều lần thì lấy bản mới nhất (tên file có mốc thời gian).
    latest = {(r.get("en", ""), *sorted(k for k in r if k != "en")): r for r in synth_rows(a.synth, fix=True)}
    fixes = collect(synth_pairs(latest.values(), cfg["data"]["synthetic_cross_pairs_per_row"], rng), c, set(), held)
    train += fixes * cfg["data"].get("fix_repeat", 1)
    # dữ liệu chưng cất NLLB (file nllb-*): lặp thêm để không bị chìm giữa OPUS
    nllb = [r for p in sorted(glob.glob(f"{a.synth}/nllb-*.jsonl.gz")) for r in read_gz(p) if not is_valid(r)]
    extra = collect(synth_pairs(nllb, cfg["data"]["synthetic_cross_pairs_per_row"], rng), c, set(), held)
    train += extra * (cfg["data"].get("nllb_repeat", 4) - 1)
    rng.shuffle(train)
    print(f"bản sửa: {len(latest)} dòng -> {len(fixes)} cặp x{cfg['data'].get('fix_repeat', 1)}")
    print(f"train={len(train)} valid={len(valid)} test={len(test_cut)} synth_rows={len(rows) + len(latest)}")
    if not train:
        raise SystemExit("Không có dữ liệu train — chạy 01 Collect data trước.")

    # 4) tokenizer + mã hoá
    if a.reuse_spm and os.path.exists(f"{a.out}/spm.model"):
        print("Giữ nguyên spm.model cũ (--reuse-spm) — token id khớp với checkpoint đã train")
    else:
        train_spm(train, cfg, a.out)
    sp = spm.SentencePieceProcessor(model_file=f"{a.out}/spm.model")
    ml = cfg["model"]["max_len"]
    kt = encode_set(train, sp, ml, f"{a.out}/train.npz")
    kv = encode_set(valid, sp, ml, f"{a.out}/valid.npz")
    with open(f"{a.out}/test.jsonl", "w", encoding="utf-8") as f:
        for la, lb, x, y in test_cut:
            f.write(json.dumps({"a_lang": la, "b_lang": lb, "a": x, "b": y}, ensure_ascii=False) + "\n")
    per_lang = Counter()
    for la, lb, _, _ in train:
        per_lang[lb if la == "en" else la] += 1
    json.dump({"train": kt, "valid": kv, "test": len(test_cut), "synthetic_rows": len(rows) + sum(1 for _ in synth_rows(a.synth, fix=True)),
               "train_pairs_per_lang": dict(per_lang),
               "fix_files": sorted(os.path.basename(p) for p in glob.glob(f"{a.synth}/fix-*"))},
              open(f"{a.out}/stats.json", "w"), indent=2, ensure_ascii=False)
    print("train.npz:", kt, "valid.npz:", kv)


if __name__ == "__main__":
    main()
