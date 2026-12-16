"""Đánh giá chrF / BLEU cho 30 hướng (en->X và X->en) trên tập test đã giữ riêng, kèm các chỉ số suy biến khi sinh
(lặp token, cụt, ký tự �, sai hệ chữ). Dùng được độc lập (CLI) và được train.py gọi định kỳ."""
import argparse
import glob
import gzip
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
import sentencepiece as spm
import torch
from sacrebleu.metrics import BLEU, CHRF

from .common import EOS, LANGS, script_ratio, tag_ids
from .diagnose import rep_stats
from .model import greedy, load_ema

BLEU_TOK = {"zh": "zh", "ja": "char", "th": "char"}
# ja/zh/th không có khoảng trắng: phần "++" của chrF++ (n-gram TỪ) coi cả câu là 1 từ nên gần như luôn bằng 0
# -> kéo điểm xuống và lệch hẳn so với BLEU. Với các ngôn ngữ này dùng chrF thuần (không n-gram từ).
NO_WORD_ORDER = {"ja", "zh", "th"}


def translate_ex(model, sp, tags, texts, tgt, max_len, bs=32):
    """Trả về (bản dịch, id thô đến trước EOS, có chạm giới hạn độ dài mà không có EOS không)."""
    ban = [tags[l] for l in LANGS]
    enc = [[tags[tgt]] + sp.encode(t)[: max_len - 3] + [EOS] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out, rows, cut = [None] * len(enc), [None] * len(enc), [False] * len(enc)
    for k in range(0, len(order), bs):
        J = order[k:k + bs]
        L = max(len(enc[j]) for j in J)
        src = torch.tensor([enc[j] + [0] * (L - len(enc[j])) for j in J])
        ys = greedy(model, src, ban, min(max_len, L * 2 + 10))
        for j, row in zip(J, ys.tolist()):
            cut[j] = EOS not in row
            row = row[: row.index(EOS)] if EOS in row else row
            row = [t for t in row if t != 0]
            rows[j], out[j] = row, sp.decode(row)
    return out, rows, cut


def translate(model, sp, tags, texts, tgt, max_len, bs=32):
    return translate_ex(model, sp, tags, texts, tgt, max_len, bs)[0]


CROSS_SAMPLE = ["vi", "ja", "ko", "zh", "th", "fr", "es", "ar"]  # chế độ 'sample': 8 ngôn ngữ -> 56 hướng X->Y


def load_cross_tests(synth_dir, langs, n):
    """Hướng X->Y (không qua tiếng Anh). OPUS chỉ có cặp en<->X nên không có đáp án cho X->Y; đáp án ở đây lấy từ các dòng
    Gemini đã bị GIỮ RIÊNG khỏi train (cùng quy tắc md5(en) % 100 == 0 mà bước 02 dùng cho tập valid) -> model chưa từng học chúng.
    Lưu ý: đáp án do Gemini dịch (không phải người dịch), và số dòng giữ riêng chỉ ~1% tổng số dòng Gemini."""
    merged = {}
    for p in sorted(glob.glob(f"{synth_dir}/*.jsonl*")):
        if os.path.basename(p).startswith("fix-"):  # bản sửa đã nằm trong train, không dùng làm đề test
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                en = r.get("en", "")
                if en and int(hashlib.md5(en.encode()).hexdigest(), 16) % 100 == 0:
                    merged.setdefault(en, {}).update({k: v for k, v in r.items() if isinstance(v, str) and v.strip()})
    rows = list(merged.values())
    tests = defaultdict(list)
    for src in langs:
        for tgt in langs:
            if src == tgt:
                continue
            for r in rows:
                if r.get(src) and r.get(tgt) and len(tests[(src, tgt)]) < n:
                    tests[(src, tgt)].append((r[src], r[tgt]))
    return tests, len(rows)


def summarize_cross(metrics):
    avg = lambda L: round(sum(L) / max(len(L), 1), 2)
    by_t, by_s = defaultdict(list), defaultdict(list)
    for k, v in metrics.items():
        a, b = k.split("->")
        by_s[a].append(v["chrf"]); by_t[b].append(v["chrf"])
    worst = sorted(((v["chrf"], k) for k, v in metrics.items()))[:10]
    return {"avg_chrf_cross": avg([v["chrf"] for v in metrics.values()]),
            "loop_rate": round(float(np.mean([v["loop_rate"] for v in metrics.values()])), 3) if metrics else 0.0,
            "by_target": {k: avg(v) for k, v in sorted(by_t.items())},
            "by_source": {k: avg(v) for k, v in sorted(by_s.items())},
            "worst": [{"dir": k, "chrf": c} for c, k in worst]}


def render_cross(cm, sm, n_rows):
    L = [f"### X→Y (không qua tiếng Anh) — {len(cm)} hướng, đáp án từ {n_rows} dòng Gemini giữ riêng",
         f"**chrF trung bình: {sm['avg_chrf_cross']} · lặp {sm['loop_rate']:.0%}** (đáp án do Gemini dịch; mẫu nhỏ nên dao động)", "",
         "| Ngôn ngữ | chrF khi là ĐÍCH | chrF khi là NGUỒN |", "|---|---|---|"]
    for l in sorted(sm["by_target"], key=lambda x: sm["by_target"][x]):
        L.append(f"| {l} | {sm['by_target'][l]} | {sm['by_source'].get(l, '-')} |")
    L += ["", "10 hướng yếu nhất: " + ", ".join(f"{w['dir']} {w['chrf']}" for w in sm["worst"])]
    return "\n".join(L)


def load_tests(path):
    tests = defaultdict(list)  # (src_lang, tgt_lang) -> [(src, ref)]
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        tests[(r["a_lang"], r["b_lang"])].append((r["a"], r["b"]))
        tests[(r["b_lang"], r["a_lang"])].append((r["b"], r["a"]))
    return tests


@torch.no_grad()
def eval_directions(model, sp, tags, tests, n, max_len, dirs=None, n_samples=2, translator=None):
    """model phải ở eval() với đúng trọng số cần đo. Trả về (metrics theo hướng, mẫu dịch)."""
    metrics, samples = {}, []
    for (s, t), items in sorted(tests.items()):
        if dirs is not None and (s, t) not in dirs:
            continue
        items = items[:n]
        hyp, rows, cut = (translator or translate_ex)(model, sp, tags, [x for x, _ in items], t, max_len)
        ref = [y for _, y in items]
        chrf = CHRF(word_order=0 if t in NO_WORD_ORDER else 2)
        c = chrf.corpus_score(hyp, [ref]).score
        c_pp = c if t not in NO_WORD_ORDER else CHRF(word_order=2).corpus_score(hyp, [ref]).score  # chrF++ cũ, để so với các lần đo trước
        b = BLEU(tokenize=BLEU_TOK.get(t, "13a")).corpus_score(hyp, [ref]).score
        st = [rep_stats(r, h) for r, h in zip(rows, hyp)]
        metrics[f"{s}->{t}"] = {
            "chrf": round(c, 2), "chrf_pp": round(c_pp, 2), "bleu": round(b, 2), "n": len(items), "chrf_kind": "chrF" if t in NO_WORD_ORDER else "chrF++",
            "loop_rate": round(float(np.mean([x["looping"] for x in st])), 3),
            "rep3": round(float(np.mean([x["rep3"] for x in st])), 3),
            "no_eos": round(float(np.mean(cut)), 3),
            "bad_char": round(float(np.mean(["\ufffd" in h for h in hyp])), 3),
            "empty": round(float(np.mean([not h.strip() for h in hyp])), 3),
            "script_ok": round(float(np.mean([script_ratio(h, t) >= 0.5 for h in hyp if h.strip()] or [0])), 3),
            "len_ratio": round(sum(len(h) for h in hyp) / max(sum(len(y) for y in ref), 1), 2)}
        for (x, y), h in list(zip(items, hyp))[:n_samples]:
            samples.append({"dir": f"{s}->{t}", "src": x, "ref": y, "hyp": h})
    return metrics, samples


def summarize(metrics, step=None):
    avg = lambda L: round(sum(L) / max(len(L), 1), 2)
    to_x = {k: v["chrf"] for k, v in metrics.items() if k.startswith("en->")}
    to_en = {k: v["chrf"] for k, v in metrics.items() if k.endswith("->en")}
    per_lang = {}
    for l in LANGS[1:]:
        a, b = metrics.get(f"en->{l}"), metrics.get(f"{l}->en")
        if a and b:
            per_lang[l] = {"en2x": a["chrf"], "x2en": b["chrf"], "gap": round(b["chrf"] - a["chrf"], 2),
                           "loop_en2x": a["loop_rate"], "loop_x2en": b["loop_rate"]}
    return {"step": step, "avg_chrf_en_to_x": avg(list(to_x.values())), "avg_chrf_x_to_en": avg(list(to_en.values())),
            "avg_chrf": avg(list(to_x.values()) + list(to_en.values())),
            "avg_chrf_pp": avg([v.get("chrf_pp", v["chrf"]) for v in metrics.values()]),  # tính như bản cũ (chrF++ cho mọi hướng)
            "gap_x2en_minus_en2x": round(avg(list(to_en.values())) - avg(list(to_x.values())), 2),
            "loop_rate": round(float(np.mean([m["loop_rate"] for m in metrics.values()])), 3) if metrics else 0.0,
            "per_lang": per_lang, "directions": metrics}


def render_metrics(metrics):
    L = ["| Hướng | chrF | chrF++ (cũ) | BLEU | lặp | cụt | script đúng | � | độ dài hyp/ref |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in metrics.items():
        star = "*" if v["chrf_kind"] == "chrF" else ""
        L.append(f"| {k} | {v['chrf']}{star} | {v.get('chrf_pp', v['chrf'])} | {v['bleu']} | {v['loop_rate']:.0%} | {v['no_eos']:.0%} | {v['script_ok']:.0%} | "
                 f"{v['bad_char']:.0%} | {v['len_ratio']} |")
    L.append("\n`*` = chrF thuần (ja/zh/th không có khoảng trắng nên bỏ phần n-gram từ của chrF++). "
             "lặp = tỉ lệ câu bị lặp token/ký tự; cụt = không sinh được EOS.")
    return "\n".join(L)


def render_balance(summary):
    L = ["| Ngôn ngữ | en→X | X→en | chênh (X→en − en→X) | lặp en→X |", "|---|---|---|---|---|"]
    for l, v in sorted(summary["per_lang"].items(), key=lambda kv: kv[1]["en2x"]):
        L.append(f"| {l} | {v['en2x']} | {v['x2en']} | {v['gap']:+} | {v['loop_en2x']:.0%} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-chrf", type=float, default=0.0)
    ap.add_argument("--cross", choices=["none", "sample", "all"], default="none",
                    help="đo thêm hướng X->Y: sample = 8 ngôn ngữ (56 hướng), all = 15 ngôn ngữ (210 hướng, LÂU hơn nhiều)")
    ap.add_argument("--cross-n", type=int, default=20, help="số câu mỗi hướng X->Y")
    ap.add_argument("--synth", default="data/synth")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, ck = load_ema(a.ckpt)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
    metrics, samples = eval_directions(model, sp, tags, load_tests(f"{a.data}/test.jsonl"), a.n, ml, n_samples=3)
    for k, v in metrics.items():
        print(f"{k}: {v['chrf_kind']} {v['chrf']}  BLEU {v['bleu']}  lặp {v['loop_rate']:.0%}")
    summary = summarize(metrics, ck["step"])
    cross_md = ""
    if a.cross != "none":
        langs = CROSS_SAMPLE if a.cross == "sample" else LANGS[1:]
        ctests, n_rows = load_cross_tests(a.synth, langs, a.cross_n)
        print(f"X->Y ({a.cross}): {len(ctests)} hướng, {n_rows} dòng Gemini giữ riêng")
        if ctests:
            cm, csamp = eval_directions(model, sp, tags, ctests, a.cross_n, ml, n_samples=2)
            csum = summarize_cross(cm)
            summary["cross"] = {**csum, "directions": cm, "heldout_rows": n_rows}
            samples += csamp
            cross_md = "\n\n" + render_cross(cm, csum, n_rows)
        else:
            cross_md = f"\n\n_Không đủ dòng Gemini giữ riêng ({n_rows}) để đo X→Y — sinh thêm dữ liệu rồi chạy lại 02._"
    passed = summary["avg_chrf"] >= a.min_chrf  # chỉ tính en<->X (OPUS), nên ngưỡng không bị ảnh hưởng bởi X->Y
    json.dump(summary, open(f"{a.out}/metrics.json", "w"), indent=2, ensure_ascii=False)
    json.dump(samples, open(f"{a.out}/samples.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{a.out}/report.md", "w", encoding="utf-8") as f:
        f.write(f"## Đánh giá @ step {ck['step']}\n\n{render_metrics(metrics)}\n\n### Cân bằng en→X và X→en\n{render_balance(summary)}\n\n"
                f"**TB en→X: {summary['avg_chrf_en_to_x']} · X→en: {summary['avg_chrf_x_to_en']} · chung: {summary['avg_chrf']} · "
                f"chênh {summary['gap_x2en_minus_en2x']:+} · lặp {summary['loop_rate']:.0%}** "
                f"(ngưỡng {a.min_chrf}: {'ĐẠT' if passed else 'KHÔNG ĐẠT'}){cross_md}\n")
    if os.environ.get("GITHUB_OUTPUT"):
        open(os.environ["GITHUB_OUTPUT"], "a").write(f"passed={'true' if passed else 'false'}\n")


if __name__ == "__main__":
    main()
