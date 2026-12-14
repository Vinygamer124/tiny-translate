"""Huấn luyện trên CPU, có thể NỐI nhiều lượt (mỗi lượt <= ~5.5 giờ của GitHub runner).
Checkpoint (model + optimizer + EMA + step) lưu ở ckpt/last.pt; khi đủ total_steps ghi ckpt/DONE.
"""
import argparse
import json
import os
import time

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from .common import BOS, EOS, LANGS, load_config, tag_ids
from .model import build


class Pairs:
    def __init__(self, path):
        z = np.load(path)
        self.a, self.ao, self.b, self.bo = z["a_ids"], z["a_off"], z["b_ids"], z["b_off"]
        self.al, self.bl = z["a_lang"], z["b_lang"]
        self.n = len(self.al)
        self.alen, self.blen = np.diff(self.ao), np.diff(self.bo)


def sampling_cdf(d, temp):
    key = np.where(d.al != 0, d.al, d.bl)  # ngôn ngữ "không phải en" của cặp
    cnt = np.bincount(key, minlength=len(LANGS)).astype(np.float64)
    p = np.where(cnt > 0, cnt ** (1.0 / temp), 0)
    p /= p.sum()
    w = p[key] / cnt[key]
    cdf = np.cumsum(w)
    return cdf / cdf[-1]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--config", default="config/config.yml")
    ap.add_argument("--max-minutes", type=float, default=320)
    a = ap.parse_args()
    cfg = load_config(a.config)
    tc, mc = cfg["train"], cfg["model"]
    t_end = time.time() + a.max_minutes * 60
    os.makedirs(a.ckpt, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, V = tag_ids(sp), sp.get_piece_size()
    tr, va = Pairs(f"{a.data}/train.npz"), Pairs(f"{a.data}/valid.npz")
    cdf = sampling_cdf(tr, tc["sampling_temperature"])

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
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M  train_pairs={tr.n}  vocab={V}")

    def save():
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step,
                    "mcfg": mc, "vocab": V}, tmp)
        os.replace(tmp, path)

    rng = np.random.default_rng(int(time.time()))

    def stream():
        while True:
            idx = np.minimum(np.searchsorted(cdf, rng.random(30000)), tr.n - 1)
            swap = rng.random(30000) < 0.5
            bs = batchify(tr, idx, swap, tc["max_tokens_per_batch"])
            for k in rng.permutation(len(bs)):
                yield make_tensors(tr, idx, swap, bs[k], tags)

    it, last_save, t0, toks = stream(), time.time(), time.time(), 0
    log = open(f"{a.ckpt}/train_log.jsonl", "a", encoding="utf-8")
    run_loss, run_n = 0.0, 0
    while step < tc["total_steps"] and time.time() < t_end:
        lr = tc["peak_lr"] * min((step + 1) / tc["warmup"], (tc["warmup"] / (step + 1)) ** 0.5)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(tc["accum_steps"]):
            s, ti, to = next(it)
            loss = F.cross_entropy(model(s, ti).reshape(-1, V), to.reshape(-1), ignore_index=0,
                                   label_smoothing=tc["label_smoothing"])
            (loss / tc["accum_steps"]).backward()
            run_loss += float(loss.detach()); run_n += 1; toks += int((s != 0).sum() + (to != 0).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        d = min(tc["ema_decay"], (1 + step) / (10 + step))
        with torch.no_grad():
            for e, p in zip(ema, model.parameters()):
                e.mul_(d).add_(p.detach(), alpha=1 - d)
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": round(run_loss / run_n, 4), "lr": round(lr, 6),
                   "tok_s": int(toks / (time.time() - t0))}
            print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush(); run_loss, run_n = 0.0, 0
        if step % tc["valid_every"] == 0:
            vl = validate(model, ema, va, tags, tc["valid_examples"], 8000)
            rec = {"step": step, "valid_loss": round(vl, 4), "valid_ppl": round(float(np.exp(vl)), 2)}
            print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
        if time.time() - last_save > tc["save_every_min"] * 60:
            save(); last_save = time.time()
    save()
    if step >= tc["total_steps"]:
        open(f"{a.ckpt}/DONE", "w").write(str(step))
    print(f"Kết thúc lượt: step={step}")


if __name__ == "__main__":
    main()
