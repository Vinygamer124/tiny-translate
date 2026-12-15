"""Bước 6 — test 200 văn bản sang 15 ngôn ngữ và ngược lại.
  - Văn bản tiếng Anh do GEMINI sinh (đa dạng chủ đề/độ dài) + Gemini dịch sẵn sang 15 ngôn ngữ làm tham chiếu. Bộ này tạo MỘT lần rồi lưu
    (release auto-state/eval200_set.json) để các đợt huấn luyện so sánh được với nhau. Không có Gemini thì dùng câu giữ riêng của OPUS (chỉ đo khứ hồi + tham chiếu từng phần).
  - Ba phép đo cho mỗi ngôn ngữ X: en→X (chrF so với tham chiếu Gemini), X→en (đầu vào = bản Gemini, chrF so với câu gốc),
    khứ hồi en→X→en (đầu vào là bản dịch của chính model, chrF so với câu gốc).
"""
import json
import math
import os
import random
import time

from sacrebleu.metrics import CHRF

from .common import LANGS, script_ratio
from .evaluate import NO_WORD_ORDER

TOPICS = ["short-video captions and comments", "everyday conversation between friends", "travel, directions and transport",
          "food, cooking and restaurants", "technology, apps and gadgets", "work, office and business emails",
          "school, study and exams", "health, sports and fitness", "shopping, prices and customer service",
          "movies, music and games", "news headlines and current events", "weather, nature and animals"]


def _chrf(hyp, ref, lang):
    return CHRF(word_order=0 if lang in NO_WORD_ORDER else 2).corpus_score(hyp, [ref]).score


# ------------------------------------------------------------------ sinh bộ test bằng Gemini
def _call(pool, fn, interval):
    """Gọi fn(model) bằng model còn sống, luân phiên; hết quota thì loại model đó."""
    from .generate_gemini import ModelUnavailable, QuotaExhausted
    while True:
        m = pool.pick()
        if m is None:
            raise QuotaExhausted("tất cả")
        st = pool.s[m]
        wait = st["next_ok"] - time.time()
        if wait > 0:
            time.sleep(wait)
        st["next_ok"], pool.last = time.time() + interval, m
        try:
            r = fn(m)
            st["ok"] += 1
            st["fails"] = 0
            return r
        except QuotaExhausted:
            st["exhausted"] = True
        except ModelUnavailable:
            st["dead"] = True
        except Exception:
            st["fails"] += 1
            if st["fails"] >= 3:
                st["dead"] = True
            raise


def generate_eval_set(models, key, g, n_texts=200, version=1, log=print):
    """Trả về (bộ test, pool) — pool.s cho biết model nào đã hết quota."""
    from .generate_gemini import GeminiPool, QuotaExhausted, ask, ask_texts, valid_translation
    langs = list(LANGS[1:])
    pool = GeminiPool(models, key, g, langs)
    interval = 60.0 / g.get("rpm", 10)
    per_topic = math.ceil(n_texts / len(TOPICS) * 1.35)
    buckets = []
    for t in TOPICS:
        try:
            buckets.append(_call(pool, lambda m: ask_texts(m, key, t, per_topic, g.get("thinking", "minimal"), g.get("timeout", 180)), interval))
        except QuotaExhausted:
            break
        except Exception as e:
            log(f"[warn] sinh văn bản chủ đề '{t}' lỗi: {e}")
    texts, seen, i = [], set(), 0
    while any(buckets) and len(texts) < n_texts:  # xen kẽ các chủ đề để bộ test đa dạng
        b = buckets[i % len(buckets)]
        while b:
            s = b.pop(0)
            if 8 <= len(s) <= 280 and s.lower() not in seen:
                seen.add(s.lower()); texts.append(s)
                break
        i += 1
        if i > 10000:
            break
    if len(texts) < 40:
        return None, pool
    refs = {l: [None] * len(texts) for l in langs}
    for s in range(0, len(texts), 10):
        batch = texts[s:s + 10]
        try:
            res = _call(pool, lambda m: ask(batch, m, key, langs, g.get("thinking", "minimal"), g.get("timeout", 180)), interval)
        except QuotaExhausted:
            log("Hết quota giữa chừng khi lấy bản dịch tham chiếu — giữ phần đã có.")
            break
        except Exception as e:
            log(f"[warn] batch tham chiếu {s} lỗi: {e}")
            continue
        norm = lambda x: " ".join(str(x).split()).lower()
        got = {norm(r.get("en", "")): r for r in res if isinstance(r, dict)} if isinstance(res, list) else {}
        for j, en in enumerate(batch):
            r = got.get(norm(en)) or (res[j] if isinstance(res, list) and len(res) == len(batch) and isinstance(res[j], dict) else None)
            if not r:
                continue
            for l in langs:
                if valid_translation(en, l, r.get(l)):
                    refs[l][s + j] = r[l].strip()
    n_ref = sum(1 for l in langs for x in refs[l] if x)
    return {"version": version, "source": "gemini", "created": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "models": models, "texts": texts, "refs": refs, "n_refs": n_ref}, pool


def fallback_eval_set(test_path, n_texts=200, version=1):
    """Không có Gemini: lấy 200 câu tiếng Anh từ tập test OPUS (tham chiếu chỉ có cho ngôn ngữ đi kèm câu đó)."""
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    rows = [r for r in rows if r["a_lang"] == "en"]
    random.Random(7).shuffle(rows)
    texts, refs, seen = [], {l: [] for l in LANGS[1:]}, set()
    for r in rows:
        if r["a"].lower() in seen or len(texts) >= n_texts:
            continue
        seen.add(r["a"].lower()); texts.append(r["a"])
        for l in refs:
            refs[l].append(r["b"] if r["b_lang"] == l else None)
    return {"version": version, "source": "opus-fallback", "created": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "models": [], "texts": texts, "refs": refs, "n_refs": len(texts)}


# ------------------------------------------------------------------ chạy test
def run_eval200(model, sp, tags, ml, eset, deadline, log=print):
    from .diagnose import rep_stats
    from .fastdec import translate_kv
    texts, refs = eset["texts"], eset["refs"]
    langs = list(LANGS[1:])
    per = {l: {} for l in langs}
    hyps, samples = {}, {l: [] for l in langs}

    def left():
        return time.time() < deadline

    # A) en -> X so với tham chiếu
    for l in langs:
        if not left():
            break
        hyp, rows, cut = translate_kv(model, sp, tags, texts, l, ml)
        hyps[l] = hyp
        idx = [i for i, r in enumerate(refs[l]) if r]
        st = [rep_stats(rows[i], hyp[i]) for i in range(len(hyp))]
        per[l].update({"script_ok": round(sum(script_ratio(h, l) >= 0.5 for h in hyp if h.strip()) / max(sum(1 for h in hyp if h.strip()), 1), 3),
                       "loop": round(sum(x["looping"] for x in st) / len(st), 3), "empty": round(sum(not h.strip() for h in hyp) / len(hyp), 3),
                       "n_ref": len(idx)})
        if idx:
            per[l]["en2x_ref"] = round(_chrf([hyp[i] for i in idx], [refs[l][i] for i in idx], l), 2)
        for i in idx[:3] or list(range(3)):
            samples[l].append({"src": texts[i], "ref": refs[l][i], "hyp": hyp[i]})
        log(f"  en→{l}: chrF {per[l].get('en2x_ref', '-')}  ({time.strftime('%H:%M:%S')})")
    # B) X -> en: đầu vào là bản dịch tham chiếu của Gemini
    for l in langs:
        if not left():
            break
        idx = [i for i, r in enumerate(refs[l]) if r]
        if not idx:
            continue
        hyp, _, _ = translate_kv(model, sp, tags, [refs[l][i] for i in idx], "en", ml)
        per[l]["x2en_ref"] = round(_chrf(hyp, [texts[i] for i in idx], "en"), 2)
    # C) khứ hồi: en -> X -> en bằng chính model
    for l in langs:
        if not left() or l not in hyps:
            continue
        back, _, _ = translate_kv(model, sp, tags, hyps[l], "en", ml)
        per[l]["roundtrip"] = round(_chrf(back, texts, "en"), 2)
        for k, s in enumerate(samples[l]):
            i = texts.index(s["src"])
            s["back"] = back[i]
    avg = lambda key: round(sum(v[key] for v in per.values() if key in v) / max(sum(1 for v in per.values() if key in v), 1), 2) \
        if any(key in v for v in per.values()) else None
    e2x, x2e, rt = avg("en2x_ref"), avg("x2en_ref"), avg("roundtrip")
    ref_avg = round((e2x + x2e) / 2, 2) if (e2x is not None and x2e is not None) else (e2x if e2x is not None else x2e)
    vals = [v["en2x_ref"] for v in per.values() if "en2x_ref" in v]
    worst = round(min(vals) / (sum(vals) / len(vals)), 3) if vals and sum(vals) > 0 else None
    tested = [l for l in langs if "en2x_ref" in per[l] or "roundtrip" in per[l]]
    return {"set_version": eset.get("version"), "set_source": eset.get("source"), "n_texts": len(texts), "langs_tested": tested,
            "per_lang": per, "en2x_ref": e2x, "x2en_ref": x2e, "ref_chrf": ref_avg, "roundtrip_chrf": rt, "worst_ratio": worst,
            "loop_rate": avg("loop"), "script_ok": avg("script_ok"), "samples": samples,
            "complete": len(tested) == len(langs) and all("x2en_ref" in per[l] or not per[l].get("n_ref") for l in langs) and all("roundtrip" in per[l] for l in langs)}


def run_opus_eval(model, sp, tags, ml, tests, n, deadline):
    """Đo 30 hướng en<->X trên tập OPUS giữ riêng bằng giải mã KV-cache (nhanh)."""
    from .evaluate import eval_directions, summarize
    from .fastdec import translate_kv
    dirs = sorted(tests)
    metrics, samples = {}, []
    for k in dirs:
        if time.time() > deadline:
            break
        m, s = eval_directions(model, sp, tags, tests, n, ml, dirs={k}, n_samples=1, translator=translate_kv)
        metrics.update(m); samples += s
    sm = summarize(metrics)
    sm["script_ok"] = round(sum(v["script_ok"] for v in metrics.values()) / max(len(metrics), 1), 3)
    sm["n_dirs"] = len(metrics)
    sm.pop("directions", None)
    return sm, samples
