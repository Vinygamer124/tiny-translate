"""Đánh giá chrF++ / BLEU cho 30 hướng (en->X và X->en) trên tập test đã giữ riêng."""
import argparse
import json
import os
from collections import defaultdict

import sentencepiece as spm
import torch
from sacrebleu.metrics import BLEU, CHRF

from .common import EOS, LANGS, tag, tag_ids
from .model import greedy, load_ema

BLEU_TOK = {"zh": "zh", "ja": "char", "th": "char"}


def translate(model, sp, tags, texts, tgt, max_len, bs=32):
    ban = [tags[l] for l in LANGS]
    enc = [[tags[tgt]] + sp.encode(t)[: max_len - 3] + [EOS] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    for k in range(0, len(order), bs):
        J = order[k:k + bs]
        L = max(len(enc[j]) for j in J)
        src = torch.tensor([enc[j] + [0] * (L - len(enc[j])) for j in J])
        ys = greedy(model, src, ban, min(max_len, L * 2 + 10))
        for j, row in zip(J, ys.tolist()):
            row = row[: row.index(EOS)] if EOS in row else row
            out[j] = sp.decode([t for t in row if t != 0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-chrf", type=float, default=0.0)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs(a.out, exist_ok=True)
    model, ck = load_ema(a.ckpt)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]

    tests = defaultdict(list)  # (src_lang, tgt_lang) -> [(src, ref)]
    for line in open(f"{a.data}/test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        tests[(r["a_lang"], r["b_lang"])].append((r["a"], r["b"]))
        tests[(r["b_lang"], r["a_lang"])].append((r["b"], r["a"]))
    chrf = CHRF(word_order=2)
    metrics, samples = {}, []
    for (s, t), items in sorted(tests.items()):
        items = items[: a.n]
        hyp = translate(model, sp, tags, [x for x, _ in items], t, ml)
        ref = [y for _, y in items]
        c = chrf.corpus_score(hyp, [ref]).score
        b = BLEU(tokenize=BLEU_TOK.get(t, "13a")).corpus_score(hyp, [ref]).score
        metrics[f"{s}->{t}"] = {"chrf": round(c, 2), "bleu": round(b, 2), "n": len(items)}
        for (x, y), h in list(zip(items, hyp))[:3]:
            samples.append({"dir": f"{s}->{t}", "src": x, "ref": y, "hyp": h})
        print(f"{s}->{t}: chrF++ {c:.1f}  BLEU {b:.1f}")
    to_x = [v["chrf"] for k, v in metrics.items() if k.startswith("en->")]
    to_en = [v["chrf"] for k, v in metrics.items() if k.endswith("->en")]
    avg = lambda L: round(sum(L) / max(len(L), 1), 2)
    summary = {"step": ck["step"], "avg_chrf_en_to_x": avg(to_x), "avg_chrf_x_to_en": avg(to_en),
               "avg_chrf": avg(to_x + to_en), "directions": metrics}
    passed = summary["avg_chrf"] >= a.min_chrf
    json.dump(summary, open(f"{a.out}/metrics.json", "w"), indent=2, ensure_ascii=False)
    json.dump(samples, open(f"{a.out}/samples.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{a.out}/report.md", "w", encoding="utf-8") as f:
        f.write(f"## Đánh giá @ step {ck['step']}\n\n| Hướng | chrF++ | BLEU |\n|---|---|---|\n")
        for k, v in metrics.items():
            f.write(f"| {k} | {v['chrf']} | {v['bleu']} |\n")
        f.write(f"\n**TB en→X: {summary['avg_chrf_en_to_x']} · X→en: {summary['avg_chrf_x_to_en']} · "
                f"chung: {summary['avg_chrf']}** (ngưỡng {a.min_chrf}: {'ĐẠT' if passed else 'KHÔNG ĐẠT'})\n")
    if os.environ.get("GITHUB_OUTPUT"):
        open(os.environ["GITHUB_OUTPUT"], "a").write(f"passed={'true' if passed else 'false'}\n")


if __name__ == "__main__":
    main()
