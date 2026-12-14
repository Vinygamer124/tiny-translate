"""Các kiểm tra chẩn đoán trước/trong khi huấn luyện:
  1. Tokenizer encode/decode (lỗi Unicode, ký tự �, <unk>)
  2. Từ vựng theo ngôn ngữ (số token/ký tự, tỉ lệ byte-fallback, phần từ vựng dành cho từng hệ chữ)
  3. Nhãn đích (tin/tout lệch 1, EOS, thẻ ngôn ngữ, hệ chữ của câu nguồn/đích, câu chép nguyên)
  4. Teacher-forcing loss + độ chính xác token theo ngôn ngữ đích / loại hướng (model có học được không)
  5. Greedy decoding: lặp token, cụt (không có EOS), ký tự �, sai hệ chữ
Chạy riêng:  python -m tinytrans.diagnose --data data/clean --ckpt ckpt/last.pt --out diag_out
Các ngưỡng cảnh báo là KINH NGHIỆM, không phải chuẩn tuyệt đối.
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from .common import BOS, EOS, LANGS, UNK, script_ratio

NON_LATIN = ["ja", "ko", "zh", "th", "hi", "ar", "ru"]
_CHAR_RUN = re.compile(r"(.)\1{4,}")


def _canon(s):
    return " ".join(unicodedata.normalize("NFKC", s).split())


# ---------------------------------------------------------------- 5. lặp / suy biến khi sinh
def rep_stats(row, hyp):
    """row: danh sách id model sinh (đến trước EOS); hyp: văn bản giải mã."""
    n = len(row)
    tri = [tuple(row[i:i + 3]) for i in range(n - 2)]
    rep3 = 1 - len(set(tri)) / len(tri) if tri else 0.0
    run = best = 1 if n else 0
    for i in range(1, n):
        run = run + 1 if row[i] == row[i - 1] else 1
        best = max(best, run)
    m = _CHAR_RUN.search(hyp)
    char_run = 0
    if m:
        c = m.group(1)
        char_run = max(len(x.group(0)) for x in re.finditer(re.escape(c) + "+", hyp))
    return {"rep3": rep3, "max_run": best, "char_run": char_run,
            "looping": rep3 > 0.5 or best >= 4 or char_run >= 5}


# ---------------------------------------------------------------- 1. tokenizer
def tokenizer_check(sp, by_lang, n=300):
    out = {}
    for l, texts in by_lang.items():
        texts = texts[:n]
        if not texts:
            continue
        exact = nfkc = fffd = unk = ntok = 0
        for t in texts:
            ids = sp.encode(t)
            dec = sp.decode(ids)
            ntok += len(ids)
            unk += sum(1 for i in ids if i == UNK)
            exact += dec == t
            nfkc += _canon(dec) == _canon(t)
            fffd += "\ufffd" in dec
        k = len(texts)
        out[l] = {"n": k, "roundtrip_exact": exact / k, "roundtrip_nfkc": nfkc / k, "fffd": fffd / k, "unk_rate": unk / max(ntok, 1)}
    return out


# ---------------------------------------------------------------- 2. từ vựng
def vocab_check(sp, by_lang, n=300):
    V = sp.get_piece_size()
    is_byte = [sp.is_byte(i) for i in range(V)]
    share = {}
    for l in NON_LATIN:
        cnt = 0
        for i in range(V):
            p = sp.id_to_piece(i).replace("\u2581", "")
            if p and not is_byte[i] and not p.startswith("<") and any(c.isalpha() for c in p) and script_ratio(p, l) >= 0.99:
                cnt += 1
        share[l] = cnt
    out = {}
    for l, texts in by_lang.items():
        texts = texts[:n]
        if not texts:
            continue
        tok = chars = byte = 0
        used = set()
        for t in texts:
            ids = sp.encode(t)
            tok += len(ids)
            chars += len(t.replace(" ", ""))
            byte += sum(1 for i in ids if is_byte[i])
            used.update(ids)
        out[l] = {"tokens_per_char": tok / max(chars, 1), "byte_rate": byte / max(tok, 1), "distinct_pieces": len(used),
                  "script_pieces_in_vocab": share.get(l)}
    return {"vocab_size": V, "byte_pieces": sum(is_byte), "langs": out}


# ---------------------------------------------------------------- 3. nhãn đích
def label_check(data, sp, tags, n=2000, seed=0):
    from .train import Pairs, make_tensors  # lazy: train.py cũng import module này
    tr = Pairs(f"{data}/train.npz")
    rng = np.random.default_rng(seed)
    idx = rng.choice(tr.n, min(n, tr.n), replace=False)
    V, tagset = sp.get_piece_size(), set(tags.values())
    bad, ex, wrong_script = Counter(), defaultdict(list), Counter()
    total = Counter()
    for swapval in (False, True):
        swap = np.full(len(idx), swapval)
        for c in range(0, len(idx), 256):
            J = list(range(c, min(c + 256, len(idx))))
            s, ti, to = make_tensors(tr, idx, swap, J, tags)
            for r, j in enumerate(J):
                i = idx[j]
                sl, tl = (tr.bl[i], tr.al[i]) if swapval else (tr.al[i], tr.bl[i])
                S, TI, TO = s[r].tolist(), ti[r].tolist(), to[r].tolist()
                S = S[: max(k for k, v in enumerate(S) if v) + 1]
                TI = TI[: max(k for k, v in enumerate(TI) if v) + 1]
                TO = TO[: max(k for k, v in enumerate(TO) if v) + 1]
                total[LANGS[tl]] += 1
                probs = []
                if 0 in S or 0 in TI or 0 in TO:
                    probs.append("PAD nằm giữa chuỗi")
                if S[0] != tags[LANGS[tl]]:
                    probs.append("thẻ đích ≠ ngôn ngữ đích")
                if S[-1] != EOS or TO[-1] != EOS:
                    probs.append("thiếu EOS")
                if TI[0] != BOS:
                    probs.append("thiếu BOS")
                if TI[1:] != TO[:-1]:
                    probs.append("tin/tout lệch nhau")
                if max(S + TI + TO) >= V:
                    probs.append("id vượt từ vựng")
                if len(TO) <= 1:
                    probs.append("câu đích rỗng")
                body_s, body_t = S[1:-1], TO[:-1]
                if body_s == body_t:
                    probs.append("nguồn = đích (chép nguyên)")
                ls_, lt_ = max(len(body_s), 1), max(len(body_t), 1)
                if LANGS[tl] not in ("ja", "zh", "ko", "th") and LANGS[sl] not in ("ja", "zh", "ko", "th") \
                        and (lt_ / ls_ > 3 or ls_ / lt_ > 3):
                    probs.append("lệch độ dài >3 lần")
                txt_t, txt_s = sp.decode(body_t), sp.decode(body_s)
                if script_ratio(txt_t, LANGS[tl]) < 0.5:
                    probs.append(f"đích không đúng hệ chữ {LANGS[tl]}")
                    wrong_script[LANGS[tl]] += 1
                if script_ratio(txt_s, LANGS[sl]) < 0.5:
                    probs.append(f"nguồn không đúng hệ chữ {LANGS[sl]}")
                for p in probs:
                    bad[p] += 1
                    if len(ex[p]) < 3:
                        ex[p].append({"src_lang": LANGS[sl], "tgt_lang": LANGS[tl], "src": txt_s[:80], "tgt": txt_t[:80]})
    return {"checked": sum(total.values()), "problems": dict(bad), "examples": dict(ex),
            "wrong_target_script_by_lang": dict(wrong_script), "checked_by_target": dict(total)}


# ---------------------------------------------------------------- 4. teacher forcing
def tf_stats(model, vd, tags, n=1500, max_tokens=8000, seed=0):
    """model phải đang ở eval() và mang đúng bộ trọng số muốn đo (vd EMA). Loss KHÔNG label smoothing."""
    import torch
    import torch.nn.functional as F
    from .train import batchify, make_tensors
    tagmap = {v: k for k, v in tags.items()}
    rng = np.random.default_rng(seed)
    idx = rng.choice(vd.n, min(n, vd.n), replace=False)
    V = model.emb.num_embeddings
    acc_t, acc_d = defaultdict(lambda: [0.0, 0, 0]), defaultdict(lambda: [0.0, 0, 0])
    with torch.no_grad():
        for swapval in (False, True):
            swap = np.full(len(idx), swapval)
            for J in batchify(vd, idx, swap, max_tokens):
                s, ti, to = make_tensors(vd, idx, swap, J, tags)
                logits = model(s, ti)
                mask = to != 0
                nll = F.cross_entropy(logits.reshape(-1, V), to.reshape(-1), ignore_index=0, reduction="none").view(to.shape)
                hit = (logits.argmax(-1) == to) & mask
                for r, j in enumerate(J):
                    i = idx[j]
                    sl, tl = (vd.bl[i], vd.al[i]) if swapval else (vd.al[i], vd.bl[i])
                    kind = "en->X" if sl == 0 else ("X->en" if tl == 0 else "X->Y")
                    v = (float((nll[r] * mask[r]).sum()), int(mask[r].sum()), int(hit[r].sum()))
                    for tab, key in ((acc_t, tagmap[int(s[r, 0])]), (acc_d, kind)):
                        for k in range(3):
                            tab[key][k] += v[k]
    fmt = lambda t: {k: {"loss": v[0] / max(v[1], 1), "acc": v[2] / max(v[1], 1), "tokens": v[1]} for k, v in sorted(t.items())}
    allv = [sum(v[k] for v in acc_t.values()) for k in range(3)]
    return {"by_target": fmt(acc_t), "by_direction": fmt(acc_d),
            "overall": {"loss": allv[0] / max(allv[1], 1), "acc": allv[2] / max(allv[1], 1), "ppl": float(np.exp(allv[0] / max(allv[1], 1)))}}


# ---------------------------------------------------------------- báo cáo
def texts_by_lang(test_path, n=300):
    out = defaultdict(list)
    if os.path.exists(test_path):
        for line in open(test_path, encoding="utf-8"):
            r = json.loads(line)
            for lang, key in ((r["a_lang"], "a"), (r["b_lang"], "b")):
                if len(out[lang]) < n:
                    out[lang].append(r[key])
    return out


def data_report(data, sp, tags, n=300):
    """Các kiểm tra 1-3 (không cần model): rẻ, chạy đầu mỗi lượt train."""
    by = texts_by_lang(f"{data}/test.jsonl", n)
    rep = {"tokenizer": tokenizer_check(sp, by, n), "vocab": vocab_check(sp, by, n)}
    if os.path.exists(f"{data}/train.npz"):
        rep["labels"] = label_check(data, sp, tags, n=1000)
    return rep


def data_warnings(rep):
    w = []
    for l, r in rep["tokenizer"].items():
        if r["roundtrip_nfkc"] < 0.98 or r["fffd"] > 0 or r["unk_rate"] > 0.005:
            w.append(f"Tokenizer {l}: round-trip {r['roundtrip_nfkc']:.1%}, �={r['fffd']:.1%}, unk={r['unk_rate']:.2%}")
    for l, r in rep["vocab"]["langs"].items():
        if r["byte_rate"] > 0.03:
            w.append(f"Từ vựng {l}: {r['byte_rate']:.1%} token là byte-fallback (chữ hiếm bị cắt thành byte, model khó sinh đúng UTF-8)")
        if l in ("ja", "ko", "zh", "th") and r["tokens_per_char"] > 1.0:
            w.append(f"Từ vựng {l}: {r['tokens_per_char']:.2f} token/ký tự (>1: câu dài ra, học khó hơn)")
    lab = rep.get("labels")
    if lab:
        for p, c in lab["problems"].items():
            if c / max(lab["checked"], 1) > 0.02:
                w.append(f"Nhãn: '{p}' ở {c}/{lab['checked']} mẫu")
    return w


def render_data_report(rep):
    L = ["#### 1–2. Tokenizer & từ vựng theo ngôn ngữ", "| Ngôn ngữ | round-trip (NFKC) | � | <unk> | token/ký tự | byte-fallback | từ vựng riêng hệ chữ |", "|---|---|---|---|---|---|---|"]
    for l in LANGS:
        t, v = rep["tokenizer"].get(l), rep["vocab"]["langs"].get(l)
        if t and v:
            L.append(f"| {l} | {t['roundtrip_nfkc']:.1%} | {t['fffd']:.1%} | {t['unk_rate']:.2%} | {v['tokens_per_char']:.2f} | "
                     f"{v['byte_rate']:.1%} | {v['script_pieces_in_vocab'] if v['script_pieces_in_vocab'] is not None else '-'} |")
    lab = rep.get("labels")
    if lab:
        L += ["", f"#### 3. Nhãn đích ({lab['checked']} mẫu, cả hai chiều)"]
        L += ([f"- {p}: {c}" for p, c in sorted(lab["problems"].items(), key=lambda x: -x[1])] or ["- không phát hiện lỗi"])
    return "\n".join(L)


def render_tf(tf):
    L = [f"**Teacher forcing (EMA): loss {tf['overall']['loss']:.3f} · ppl {tf['overall']['ppl']:.1f} · acc token {tf['overall']['acc']:.1%}**",
         "| Loại hướng | loss | acc |", "|---|---|---|"]
    L += [f"| {k} | {v['loss']:.3f} | {v['acc']:.1%} |" for k, v in tf["by_direction"].items()]
    L += ["", "| Đích | loss | acc |", "|---|---|---|"]
    L += [f"| {k} | {v['loss']:.3f} | {v['acc']:.1%} |" for k, v in tf["by_target"].items()]
    return "\n".join(L)


def main():
    import sentencepiece as spm
    import torch
    from .common import load_config, tag_ids
    from .evaluate import eval_directions, load_tests, render_metrics
    from .model import build, load_ema
    from .train import Pairs
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--out", default="diag_out")
    ap.add_argument("--n", type=int, default=32, help="số câu mỗi hướng cho greedy decoding")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags = tag_ids(sp)
    rep = data_report(a.data, sp, tags)
    md = ["## Chẩn đoán", render_data_report(rep)]
    warns = data_warnings(rep)
    out = {"data": rep, "warnings": warns}
    if os.path.exists(a.ckpt):
        model, ck = load_ema(a.ckpt)
        model.eval()
        tf = tf_stats(model, Pairs(f"{a.data}/valid.npz"), tags)
        tests = load_tests(f"{a.data}/test.jsonl")
        metrics, samples = eval_directions(model, sp, tags, tests, a.n, ck["mcfg"]["max_len"])
        loop = np.mean([m["loop_rate"] for m in metrics.values()])
        out.update({"step": ck["step"], "teacher_forcing": tf, "greedy": metrics, "loop_rate": float(loop)})
        md += ["", f"#### 4. Teacher forcing @ step {ck['step']}", render_tf(tf),
               "", f"#### 5. Greedy decoding ({a.n} câu/hướng) — tỉ lệ đầu ra bị lặp/suy biến: **{loop:.0%}**", render_metrics(metrics)]
        if loop > 0.3:
            warns.append(f"Greedy: {loop:.0%} đầu ra bị lặp token/ký tự — dấu hiệu model còn non hoặc suy biến")
        if tf["overall"]["acc"] < 0.3:
            warns.append(f"Teacher forcing: acc token chỉ {tf['overall']['acc']:.0%} — model chưa học được ánh xạ nguồn→đích")
        json.dump(samples, open(f"{a.out}/samples.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    else:
        md.append("\n_Chưa có checkpoint — bỏ qua kiểm tra 4–5._")
    md.insert(1, "### Cảnh báo\n" + ("\n".join(f"- ⚠️ {w}" for w in warns) if warns else "- không có") + "\n")
    text = "\n".join(md)
    open(f"{a.out}/diag.md", "w", encoding="utf-8").write(text)
    json.dump(out, open(f"{a.out}/diag.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
