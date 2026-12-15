"""Bước 5 — tinh chỉnh cân bằng KÍCH THƯỚC FILE / HIỆU SUẤT / CHẤT LƯỢNG DỊCH, chưa cần xuất ONNX.

Mỗi phương án triển khai (fp32, fp16, int8 theo tensor, int8 theo kênh, int4 theo nhóm 32) được mô phỏng bằng lượng tử hoá GIẢ trên trọng số
(làm tròn rồi nhân lại) rồi dịch thật bộ test giữ riêng -> đo chất lượng thật của phương án đó (chưa tính nhiễu lượng tử hoá kích hoạt của ORT,
nên bước xuất ONNX thật vẫn kiểm tra lại). Dung lượng gói tính theo cấu trúc xuất thật (bảng embedding nằm 3 lần trong gói: encoder, decoder, chiếu đầu ra;
công thức khớp số đo thật 127.2 / 63.7 / 32.4 MB). Tốc độ = tốc độ fp32 đo ở bước 4 × tỉ lệ tốc độ của từng phương án (ban đầu là số đo của chính
dự án này, tự cập nhật bằng số đo thật sau mỗi lần xuất ONNX).

Điểm cân bằng = wq×chất lượng + wp×tốc độ + ws×kích thước (0-100), chỉ xét phương án có mất chrF <= max_drop và khớp bản fp32 >= min_agree.
"""
import copy
import time

from sacrebleu.metrics import CHRF

from .common import LANGS
from .evaluate import NO_WORD_ORDER

FLOAT_VARIANTS = {"fp32", "fp16"}


def _q(w, mode):
    import torch
    if mode == "fp16":
        return w.half().float()
    if mode == "int8":
        s = w.abs().max().clamp(min=1e-8) / 127
        return (w / s).round().clamp(-127, 127) * s
    if mode == "int8pc":
        s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
        return (w / s).round().clamp(-127, 127) * s
    if mode == "int4":
        g = 32
        r, c = w.shape
        pad = (-c) % g
        w2 = torch.nn.functional.pad(w, (0, pad)) if pad else w
        w2 = w2.reshape(r, -1, g)
        s = w2.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
        out = ((w2 / s).round().clamp(-8, 7) * s).reshape(r, -1)
        return out[:, :c]
    return w


def fake_quant(model, mode):
    import torch
    m = copy.deepcopy(model)
    if mode != "fp32":
        with torch.no_grad():
            for _, p in m.named_parameters():
                if p.dim() == 2:
                    p.copy_(_q(p, mode))
    return m.eval()


def package_mb(model, variant):
    """Dung lượng gói ONNX dự kiến (MB)."""
    emb_n = model.emb.weight.numel()
    n2d = sum(p.numel() for n, p in model.named_parameters() if p.dim() == 2 and not n.startswith("emb"))
    n1d = sum(p.numel() for p in model.parameters() if p.dim() == 1)
    rows = sum(p.shape[0] for p in model.parameters() if p.dim() == 2)
    per = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0, "int8pc": 1.0, "int4": 0.5 + 2.0 / 32}[variant]
    b = (n2d + 3 * emb_n) * per + n1d * (2.0 if variant == "fp16" else 4.0)
    if variant == "int8pc":
        b += rows * 4
    return b / 1e6


def _chrf_set(res, base=None):
    vals = []
    for k, (hyp, ref) in res.items():
        t = k[1]
        refs = base[k][0] if base is not None else ref
        vals.append(CHRF(word_order=0 if t in NO_WORD_ORDER else 2).corpus_score(hyp, [refs]).score)
    return sum(vals) / max(len(vals), 1)


def _run_set(model, sp, tags, tests, dirs, n, ml, deadline):
    from .fastdec import translate_kv
    out = {}
    for k in dirs:
        if time.time() > deadline:
            return None
        items = tests[k][:n]
        hyp, _, _ = translate_kv(model, sp, tags, [x for x, _ in items], k[1], ml)
        out[k] = (hyp, [y for _, y in items])
    return out


def speed_ratios(state, tc):
    r = dict(tc["speed_prior"])
    r.update((state or {}).get("speed_ratio", {}))
    return r


def run_tune(ckpt, data, bench, cfg, state, scale, deadline):
    import sentencepiece as spm
    from .common import tag_ids
    from .evaluate import load_tests
    from .model import load_ema
    ac = cfg["auto"]
    tc, pfc = ac["tune"], ac["phone_full"]
    model, ck = load_ema(ckpt)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=f"{data}/spm.model")
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
    tests = load_tests(f"{data}/test.jsonl")
    n = max(8, int(round(tc["n_per_dir"] * scale)))
    dirs = sorted(tests)
    base = _run_set(model, sp, tags, tests, dirs, n, ml, deadline)
    if base is None:
        raise RuntimeError("hết thời gian ngay ở bản fp32")
    base_chrf = _chrf_set(base)
    ratios = speed_ratios(state, tc)
    profiles = (bench or {}).get("profiles", {})
    weights = pfc["weights"]
    cands = []
    for v in ["fp32"] + [x for x in tc["candidates"] if x != "fp32"]:
        if v == "fp32":
            res = base
        else:
            if time.time() > deadline:
                cands.append({"variant": v, "skipped": "hết thời gian"})
                continue
            res = _run_set(fake_quant(model, v), sp, tags, tests, dirs, n, ml, deadline)
            if res is None:
                cands.append({"variant": v, "skipped": "hết thời gian"})
                continue
        chrf = _chrf_set(res)
        agree = 100.0 if v == "fp32" else _chrf_set(res, base)
        size = package_mb(model, v)
        est, lat_scores, wsum = {}, {}, 0.0
        for pn, pr in profiles.items():
            if "ms_tb" not in pr:
                continue
            pen = pr["fp32_penalty"] if v in FLOAT_VARIANTS else 1.0
            e = pr["ms_tb"] * pr["slowdown"] * ratios.get(v, 1.0) * pen
            est[pn] = e
            lat_scores[pn] = 100.0 * min(1.0, pr["budget_ms"] / e)
        if lat_scores:
            wsum = sum(weights.get(p, 1.0) for p in lat_scores)
            speed = sum(weights.get(p, 1.0) * s for p, s in lat_scores.items()) / wsum
        else:
            speed = None
        drop = base_chrf - chrf
        q_score = max(0.0, 100.0 - tc["drop_penalty"] * max(0.0, drop))
        s_score = 100.0 * min(1.0, tc["size_budget_mb"] / size)
        w = tc["weights"]
        bal = w["quality"] * q_score + w["speed"] * (speed if speed is not None else 50.0) + w["size"] * s_score
        ok = (drop <= tc["max_drop"]) and (agree >= tc["min_agree"])
        cands.append({"variant": v, "chrf": round(chrf, 2), "drop": round(drop, 2), "agree": round(agree, 1), "size_mb": round(size, 1),
                      "est_ms": {k: round(x) for k, x in est.items()}, "speed_score": None if speed is None else round(speed, 1),
                      "size_score": round(s_score, 1), "quality_score": round(q_score, 1), "balance": round(bal, 1), "acceptable": bool(ok)})
        print(f"  {v:7s} chrF {chrf:5.2f} (mất {drop:+.2f}) khớp fp32 {agree:5.1f} · {size:6.1f} MB · điểm cân bằng {bal:5.1f}" + ("" if ok else "  ✗"))
    done = [c for c in cands if "chrf" in c]
    pool = [c for c in done if c["acceptable"]] or [c for c in done if c["variant"] == "fp32"]
    sel = max(pool, key=lambda c: c["balance"])
    est_w, est_m = sel["est_ms"].get("weak"), sel["est_ms"].get("mid")
    export_variants = ["fp32"] + ([sel["variant"]] if sel["variant"] != "fp32" else [])
    if sel["variant"] == "int4" and "int8pc" not in export_variants:
        export_variants.append("int8pc")   # phương án dự phòng nếu int4 không qua kiểm tra thật
    return {"n_per_dir": n, "directions": len(dirs), "base_chrf": round(base_chrf, 2), "candidates": cands, "selected": sel["variant"],
            "bal": {"variant": sel["variant"], "size_mb": sel["size_mb"], "drop": sel["drop"], "est_ms_weak": est_w, "est_ms_mid": est_m},
            "export_variants": export_variants}
