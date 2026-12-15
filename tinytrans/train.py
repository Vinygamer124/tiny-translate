"""Huấn luyện trên CPU, có thể NỐI nhiều lượt (mỗi lượt <= ~5.5 giờ của GitHub runner).
Checkpoint (model + optimizer + EMA + step) lưu ở ckpt/last.pt; khi đủ total_steps ghi ckpt/DONE.
Huấn luyện KẾT HỢP đánh giá: đầu mỗi lượt kiểm tra dữ liệu/tokenizer, định kỳ (train.eval_every step) và cuối mỗi lượt chạy
mini-eval (teacher-forcing + dịch thử 30 hướng bằng trọng số EMA) rồi ghi ckpt/eval_history.jsonl, ckpt/eval_latest.md.
"""
import argparse
import json
import os
import time

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from .balance import lang_ids, sampling_cdf as _cdf, swap_prob
from .common import BOS, EOS, LANGS, load_config, tag_ids
from .diagnose import data_report, data_warnings, render_data_report, render_tf, tf_stats
from .model import build


class Pairs:
    def __init__(self, path):
        z = np.load(path)
        self.a, self.ao, self.b, self.bo = z["a_ids"], z["a_off"], z["b_ids"], z["b_off"]
        self.al, self.bl = z["a_lang"], z["b_lang"]
        self.n = len(self.al)
        self.alen, self.blen = np.diff(self.ao), np.diff(self.bo)


def sampling_cdf(d, temp, focus=(), boost=1.0):
    return _cdf(d.al, d.bl, temp, focus, boost)


def batchify(d, idx, swap, max_tokens):
    sl = np.where(swap, d.blen[idx], d.alen[idx]) + 2
    tl = np.where(swap, d.alen[idx], d.blen[idx]) + 1
    mx = np.maximum(sl, tl)
    batches, cur, cur_max = [], [], 0
    for j in np.argsort(mx, kind="stable"):
        m = int(mx[j])
        if cur and max(cur_max, m) * (len(cur) + 1) > max_tokens:
            batches.append(cur); cur, cur_max = [], 0
        cur.append(int(j)); cur_max = max(cur_max, m)
    if cur:
        batches.append(cur)
    return batches


def _pad(rows):
    out = np.zeros((len(rows), max(len(r) for r in rows)), dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return torch.from_numpy(out)


def make_tensors(d, idx, swap, J, tags):
    src, tin, tout = [], [], []
    for j in J:
        i = idx[j]
        A, B = d.a[d.ao[i]:d.ao[i + 1]], d.b[d.bo[i]:d.bo[i + 1]]
        if swap[j]:
            s, t, tl = B, A, d.al[i]
        else:
            s, t, tl = A, B, d.bl[i]
        src.append(np.concatenate(([tags[LANGS[tl]]], s, [EOS])))
        tin.append(np.concatenate(([BOS], t)))
        tout.append(np.concatenate((t, [EOS])))
    return _pad(src), _pad(tin), _pad(tout)


@torch.no_grad()
def validate(model, ema, vd, tags, n, max_tokens):
    backup = [p.detach().clone() for p in model.parameters()]
    for p, e in zip(model.parameters(), ema):
        p.data.copy_(e)
    model.eval()
    idx = np.arange(min(n, vd.n))
    swap = (idx % 2 == 1)
    tot, cnt = 0.0, 0
    for J in batchify(vd, idx, swap, max_tokens):
        s, ti, to = make_tensors(vd, idx, swap, J, tags)
        loss = F.cross_entropy(model(s, ti).reshape(-1, model.emb.num_embeddings), to.reshape(-1),
                               ignore_index=0, reduction="sum")
        tot += float(loss); cnt += int((to != 0).sum())
    for p, b in zip(model.parameters(), backup):
        p.data.copy_(b)
    model.train()
    return tot / max(cnt, 1)


def append_summary(text):
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write(text + "\n")


class EmaWeights:
    """Tạm thay trọng số model bằng EMA (để đo), thoát ra thì trả lại và về chế độ train."""

    def __init__(self, model, ema):
        self.m, self.e = model, ema

    def __enter__(self):
        self.b = [p.detach().clone() for p in self.m.parameters()]
        for p, e in zip(self.m.parameters(), self.e):
            p.data.copy_(e)
        self.m.eval()
        return self.m

    def __exit__(self, *exc):
        for p, b in zip(self.m.parameters(), self.b):
            p.data.copy_(b)
        self.m.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--config", default="config/config.yml")
    ap.add_argument("--max-minutes", type=float, default=320)
    ap.add_argument("--total-steps", type=int, default=None, help="ghi đè train.total_steps trong config")
    ap.add_argument("--skip-checks", action="store_true", help="bỏ kiểm tra dữ liệu đầu lượt (pipeline tự động chạy nhiều lát liên tiếp)")
    ap.add_argument("--no-final-eval", action="store_true", help="không chạy mini-eval cuối lượt (dành cho các lát giữa chừng)")
    ap.add_argument("--lr-decay-minutes", type=float, default=0.0,
                    help="cooldown: nhân learning rate với hệ số giảm tuyến tính 1 -> 0.03 trong số phút này (pipeline tự động dùng khi bão hoà)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tc, mc = cfg["train"], cfg["model"]
    if a.total_steps:
        tc["total_steps"] = a.total_steps
    t_end = time.time() + a.max_minutes * 60
    os.makedirs(a.ckpt, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, V = tag_ids(sp), sp.get_piece_size()
    tr, va = Pairs(f"{a.data}/train.npz"), Pairs(f"{a.data}/valid.npz")
    focus, boost, p_en2x = lang_ids(tc.get("focus_langs")), tc.get("focus_boost", 1.0), tc.get("en_to_x_prob", 0.5)
    cdf = sampling_cdf(tr, tc["sampling_temperature"], focus, boost)

    torch.manual_seed(tc["seed"])
    model = build(V, mc).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["peak_lr"], betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    ema = [p.detach().clone() for p in model.parameters()]
    step, path = 0, f"{a.ckpt}/last.pt"
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["mcfg"] == mc and ck["vocab"] == V, "Config model/tokenizer đã đổi — dùng reset=true để train lại"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); ema = ck["ema"]; step = ck["step"]
        print(f"Tiếp tục từ step {step}")
    step0 = step
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M  train_pairs={tr.n}  vocab={V}  total_steps={tc['total_steps']}")
    print(f"cân bằng: P(en→X)={p_en2x:.0%}  ngôn ngữ ưu tiên={tc.get('focus_langs') or 'không'} x{boost}  "
          f"nhiệt độ lấy mẫu={tc['sampling_temperature']}")

    tests = None
    if os.path.exists(f"{a.data}/test.jsonl"):
        from .evaluate import load_tests
        tests = load_tests(f"{a.data}/test.jsonl")
    log = open(f"{a.ckpt}/train_log.jsonl", "a", encoding="utf-8")

    def jlog(rec, echo=True):
        if echo:
            print(json.dumps(rec, ensure_ascii=False))
        log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()

    # ---- kiểm tra 1-3 (tokenizer / từ vựng / nhãn) — rẻ, chạy đầu mỗi lượt
    if not a.skip_checks:
        try:
            rep = data_report(a.data, sp, tags)
            warns = data_warnings(rep)
            for w in warns:
                print("[CẢNH BÁO dữ liệu]", w)
            json.dump(rep, open(f"{a.ckpt}/data_checks.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
            append_summary(f"### Kiểm tra dữ liệu (đầu lượt, step {step})\n" + render_data_report(rep) +
                           ("\n\n" + "\n".join(f"- ⚠️ {w}" for w in warns) if warns else ""))
            jlog({"step": step, "data_checks": {"warnings": warns}}, echo=False)
        except Exception as e:  # không để kiểm tra làm hỏng việc train
            print("[warn] kiểm tra dữ liệu lỗi:", repr(e))

    def save():
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step,
                    "mcfg": mc, "vocab": V}, tmp)
        os.replace(tmp, path)

    def run_eval(reason):
        """Teacher-forcing + dịch thử (greedy) bằng trọng số EMA. Không bao giờ làm dừng quá trình train."""
        try:
            from .evaluate import eval_directions, render_balance, render_metrics, summarize
            t_e = time.time()
            with EmaWeights(model, ema):
                tf = tf_stats(model, va, tags, n=tc.get("eval_tf_n", 1000))
                metrics, samples = eval_directions(model, sp, tags, tests, tc.get("eval_n", 32), mc["max_len"], n_samples=1) \
                    if tests else ({}, [])
            sm = summarize(metrics, step)
            print(f"\n===== ĐÁNH GIÁ @ step {step} ({reason}, {time.time() - t_e:.0f}s) =====")
            print(f"teacher-forcing: loss {tf['overall']['loss']:.3f} ppl {tf['overall']['ppl']:.1f} acc {tf['overall']['acc']:.1%}"
                  f" | en→X acc {tf['by_direction'].get('en->X', {}).get('acc', 0):.1%}"
                  f" X→en acc {tf['by_direction'].get('X->en', {}).get('acc', 0):.1%}")
            print(f"chrF: en→X {sm['avg_chrf_en_to_x']} · X→en {sm['avg_chrf_x_to_en']} · chênh {sm['gap_x2en_minus_en2x']:+} "
                  f"· đầu ra bị lặp {sm['loop_rate']:.0%}")
            for l, v in sorted(sm["per_lang"].items(), key=lambda kv: kv[1]["en2x"]):
                acc = tf["by_target"].get(l, {}).get("acc", 0)
                mark = " ← ưu tiên" if l in (tc.get("focus_langs") or []) else ""
                print(f"  {l}: en→X {v['en2x']:5.1f}  X→en {v['x2en']:5.1f}  lặp {v['loop_en2x']:.0%}  tf_acc→{l} {acc:.1%}{mark}")
            for sm_ in samples:
                if sm_["dir"].startswith("en->") and sm_["dir"][4:] in (tc.get("focus_langs") or []):
                    print(f"  [{sm_['dir']}] {sm_['src'][:60]!r} => {sm_['hyp'][:80]!r}  (ref {sm_['ref'][:50]!r})")
            rec = {"step": step, "reason": reason, "tf_overall": tf["overall"], "tf_by_direction": tf["by_direction"],
                   "tf_acc_by_target": {k: round(v["acc"], 4) for k, v in tf["by_target"].items()},
                   "chrf_en_to_x": sm["avg_chrf_en_to_x"], "chrf_x_to_en": sm["avg_chrf_x_to_en"],
                   "gap": sm["gap_x2en_minus_en2x"], "loop_rate": sm["loop_rate"], "per_lang": sm["per_lang"]}
            with open(f"{a.ckpt}/eval_history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jlog({"step": step, "eval": {k: rec[k] for k in ("chrf_en_to_x", "chrf_x_to_en", "gap", "loop_rate")},
                  "tf_acc": round(tf["overall"]["acc"], 4)}, echo=False)
            md = (f"## Đánh giá @ step {step} ({reason})\n\n{render_tf(tf)}\n\n### Cân bằng en→X / X→en\n{render_balance(sm)}\n\n"
                  f"### Chi tiết {tc.get('eval_n', 32)} câu/hướng\n{render_metrics(metrics)}\n")
            open(f"{a.ckpt}/eval_latest.md", "w", encoding="utf-8").write(md)
            append_summary(md)
        except Exception as e:
            print("[warn] đánh giá lỗi (train vẫn tiếp tục):", repr(e))

    rng = np.random.default_rng(int(time.time()))

    def stream():
        while True:
            idx = np.minimum(np.searchsorted(cdf, rng.random(30000)), tr.n - 1)
            swap = rng.random(30000) < swap_prob(tr.al[idx], tr.bl[idx], p_en2x)
            bs = batchify(tr, idx, swap, tc["max_tokens_per_batch"])
            for k in rng.permutation(len(bs)):
                yield make_tensors(tr, idx, swap, bs[k], tags)

    tagmap = torch.full((V,), -1, dtype=torch.long)
    for i, l in enumerate(LANGS):
        tagmap[tags[l]] = i
    NL = len(LANGS)
    lang_sum, lang_tok, lang_seq = torch.zeros(NL), torch.zeros(NL), torch.zeros(NL)

    it, last_save, t0, toks = stream(), time.time(), time.time(), 0
    run_loss, run_n, gn_sum, gn_n = 0.0, 0, 0.0, 0
    prev_en, prev_all = 0.0, 0.0
    eval_every, last_eval = tc.get("eval_every", 2000), -1
    while step < tc["total_steps"] and time.time() < t_end:
        lr = tc["peak_lr"] * min((step + 1) / tc["warmup"], (tc["warmup"] / (step + 1)) ** 0.5)
        if a.lr_decay_minutes > 0:
            lr *= max(0.03, 1.0 - (time.time() - t0) / (a.lr_decay_minutes * 60.0))
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(tc["accum_steps"]):
            s, ti, to = next(it)
            logits = model(s, ti)
            l = F.cross_entropy(logits.reshape(-1, V), to.reshape(-1), ignore_index=0,
                                label_smoothing=tc["label_smoothing"], reduction="none").view(to.shape)
            mask = to != 0
            loss = l.sum() / mask.sum().clamp(min=1)
            (loss / tc["accum_steps"]).backward()
            with torch.no_grad():
                li = tagmap[s[:, 0]]
                lang_sum.index_add_(0, li, (l.detach() * mask).sum(1))
                lang_tok.index_add_(0, li, mask.sum(1).to(torch.float32))
                lang_seq.index_add_(0, li, torch.ones(len(li)))
            run_loss += float(loss.detach()); run_n += 1; toks += int((s != 0).sum() + (to != 0).sum())
        gn_sum += float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); gn_n += 1
        opt.step(); opt.zero_grad(set_to_none=True)
        d = min(tc["ema_decay"], (1 + step) / (10 + step))
        with torch.no_grad():
            for e, p in zip(ema, model.parameters()):
                e.mul_(d).add_(p.detach(), alpha=1 - d)
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            sps = (step - step0) / max(el, 1e-9)
            tot_seq = float(lang_seq.sum())
            en_share = (float(lang_seq[0]) - prev_en) / max(tot_seq - prev_all, 1)
            prev_en, prev_all = float(lang_seq[0]), tot_seq
            jlog({"step": step, "loss": round(run_loss / run_n, 4), "lr": round(lr, 6), "gnorm": round(gn_sum / gn_n, 3),
                  "tok_s": int(toks / el), "step_s": round(1 / sps, 2) if sps else None,
                  "eta_h": round((tc["total_steps"] - step) / sps / 3600, 1) if sps else None,
                  "tgt_en_share": round(en_share, 3)})
            run_loss, run_n, gn_sum, gn_n = 0.0, 0, 0.0, 0
        if step % 500 == 0:
            ll = {LANGS[i]: round(float(lang_sum[i] / lang_tok[i]), 3) for i in range(NL) if lang_tok[i] > 0}
            sh = {LANGS[i]: round(float(lang_seq[i] / lang_seq.sum()), 3) for i in range(NL) if lang_seq[i] > 0}
            jlog({"step": step, "lang_loss": ll, "lang_seq_share": sh})
            lang_sum.zero_(); lang_tok.zero_(); lang_seq.zero_(); prev_en, prev_all = 0.0, 0.0
        if step % tc["valid_every"] == 0:
            vl = validate(model, ema, va, tags, tc["valid_examples"], 8000)
            jlog({"step": step, "valid_loss": round(vl, 4), "valid_ppl": round(float(np.exp(vl)), 2)})
        if time.time() - last_save > tc["save_every_min"] * 60:
            save(); last_save = time.time()
        if tests and eval_every and step % eval_every == 0 and time.time() < t_end - 240:
            run_eval("định kỳ"); last_eval = step
    save()
    if step >= tc["total_steps"]:
        open(f"{a.ckpt}/DONE", "w").write(str(step))
    print(f"Kết thúc lượt: step={step}")
    if tests and tc.get("eval_at_end", True) and step != last_eval and not a.no_final_eval:
        run_eval("cuối lượt")


if __name__ == "__main__":
    main()
