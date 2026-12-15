"""Xuất ONNX đầy đủ (fp32) + NHIỀU bản lượng tử hoá, cho cả hai kiểu đồ thị: (1) cũ encoder/decoder, (2) KV-cache encoder_kv/decoder_kv.
Biến thể: fp32 (đầy đủ), fp16, int8 (per-tensor), int8pc (per-channel), uint8, int4 (weight-only, thử nghiệm).
Mỗi bản được kiểm tra so với PyTorch bằng teacher-forcing logits (độ lệch logit + % token top-1 khớp) và đo ms/câu.
MỘT bản lỗi/kém chỉ bị ghi vào báo cáo, không làm dừng cả lần export (chỉ dừng khi chính bản fp32 gốc hỏng)."""
import argparse
import json
import os
import shutil
import time
import zipfile

import numpy as np
import onnx
import sentencepiece as spm
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sacrebleu.metrics import CHRF

from .common import BOS, EOS, LANGS, NAMES, PAD, UNK, load_config, tag_ids
from .infer_onnx import OnnxTranslator
from .model import greedy, load_ema


# ---------------- bản cũ (không cache) ----------------
class Enc(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, src_ids):
        return self.m.encode(src_ids)[0]


class Dec(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, tgt_ids, memory, src_ids):
        smask = (src_ids == PAD)[:, None, None, :].to(torch.float32) * -1e4
        return self.m.decode(tgt_ids, memory, smask)[:, -1, :]


# ---------------- bản KV-cache ----------------
class EncKV(nn.Module):
    """src_ids -> smask + (cross_k_i, cross_v_i) cho từng tầng decoder."""

    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, src_ids):
        mem, smask = self.m.encode(src_ids)
        outs = [smask]
        for k, v in self.m.cross_kv(mem):
            outs += [k, v]
        return tuple(outs)


class DecStep(nn.Module):
    """(tok, step, smask, past_k_i/past_v_i..., cross_k_i/cross_v_i...) -> (logits, new_k_i/new_v_i...)"""

    def __init__(self, m):
        super().__init__(); self.m, self.L = m, len(m.dec)

    def forward(self, tok, step, smask, *flat):
        L = self.L
        past = [(flat[2 * i], flat[2 * i + 1]) for i in range(L)]
        cross = [(flat[2 * L + 2 * i], flat[2 * L + 2 * i + 1]) for i in range(L)]
        logits, new = self.m.decode_step(tok, step, past, cross, smask)
        return (logits,) + tuple(t for kv in new for t in kv)


def _export(mod, args, path, ins, outs, dyn, opset):
    # QUAN TRỌNG: wrapper (Enc/Dec/...) mới tạo mặc định ở chế độ train. torch.onnx.export lưu rồi KHÔI PHỤC chế độ này
    # sau khi xuất -> gọi train(True) đệ quy lên model dùng chung => bật lại dropout, làm logit tham chiếu PyTorch bị nhiễu
    # (hiện ra thành "ONNX lệch 37%" dù ONNX đúng). Đặt eval() cho wrapper để khỏi bị bật lại.
    mod.eval()
    try:
        torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                          opset_version=opset, dynamo=False)
    except TypeError:  # torch cũ không có tham số dynamo
        torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                          opset_version=opset)
    onnx.checker.check_model(path)


GRAPHS = {"plain": ("encoder", "decoder"), "kv": ("encoder_kv", "decoder_kv")}
ALL_VARIANTS = ["fp32", "fp16", "int8", "int8pc", "uint8", "int4"]
# ngưỡng % token top-1 khớp PyTorch (teacher forcing) để coi là "đạt" — KINH NGHIỆM, không phải chuẩn
THRESH = {"fp32": 0.98, "fp16": 0.95, "int8": 0.85, "int8pc": 0.85, "uint8": 0.85, "int4": 0.80}
DESC = {"fp32": "đầy đủ, không lượng tử", "fp16": "trọng số float16 (nhỏ ~1/2, vào/ra vẫn fp32)",
        "int8": "int8 động, per-tensor", "int8pc": "int8 động, per-channel (thường chính xác hơn)",
        "uint8": "uint8 động (hợp CPU x86 cũ)", "int4": "int4 weight-only (MatMulNBits, thử nghiệm)"}


# ---------------- xuất fp32 ----------------
def export_plain(model, out, opset):
    src = torch.randint(4, 100, (2, 9)); src[1, 6:] = PAD
    tgt = torch.randint(4, 100, (2, 5))
    mem = Enc(model)(src)
    _export(Enc(model), (src,), f"{out}/encoder.fp32.onnx", ["src_ids"], ["memory"],
            {"src_ids": {0: "B", 1: "S"}, "memory": {0: "B", 1: "S"}}, opset)
    _export(Dec(model), (tgt, mem, src), f"{out}/decoder.fp32.onnx", ["tgt_ids", "memory", "src_ids"], ["logits"],
            {"tgt_ids": {0: "B", 1: "T"}, "memory": {0: "B", 1: "S"}, "src_ids": {0: "B", 1: "S"}, "logits": {0: "B"}},
            opset)


def export_kv(model, out, opset):
    L, h, dk = len(model.dec), model.dec[0].cross.h, model.dec[0].cross.dk
    src = torch.randint(4, 100, (2, 9)); src[1, 6:] = PAD
    enc = EncKV(model)
    res = enc(src)
    kvn = lambda pre: [f"{pre}_{kv}_{i}" for i in range(L) for kv in "kv"]
    enc_out = ["smask"] + kvn("cross")
    dyn_e = {"src_ids": {0: "B", 1: "S"}, "smask": {0: "B", 3: "S"}}
    dyn_e.update({n: {0: "B", 2: "S"} for n in kvn("cross")})
    _export(enc, (src,), f"{out}/encoder_kv.fp32.onnx", ["src_ids"], enc_out, dyn_e, opset)

    B, T = 2, 3  # T = độ dài cache khi trace (lúc chạy thật có thể = 0)
    tok, step = torch.randint(4, 100, (B, 1)), torch.tensor([T])
    past = [torch.randn(B, h, T, dk) for _ in range(2 * L)]
    ins = ["tok", "step", "smask"] + kvn("past") + kvn("cross")
    outs = ["logits"] + kvn("new")
    dyn = {"tok": {0: "B"}, "smask": {0: "B", 3: "S"}, "logits": {0: "B"}}
    dyn.update({n: {0: "B", 2: "T"} for n in kvn("past")})
    dyn.update({n: {0: "B", 2: "S"} for n in kvn("cross")})
    dyn.update({n: {0: "B", 2: "T1"} for n in kvn("new")})
    _export(DecStep(model), (tok, step, res[0], *past, *res[1:]), f"{out}/decoder_kv.fp32.onnx", ins, outs, dyn, opset)


# ---------------- lượng tử hoá ----------------
def _qdyn(src, dst, qtype, per_channel=False):
    kw = {"weight_type": qtype}
    if per_channel:
        kw["per_channel"] = True
    try:
        quantize_dynamic(src, dst, extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT}, **kw)
    except TypeError:
        quantize_dynamic(src, dst, **kw)


def _fp16(src, dst):
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except Exception:
        from onnxconverter_common.float16 import convert_float_to_float16
    onnx.save(convert_float_to_float16(onnx.load(src), keep_io_types=True), dst)


def _int4(src, dst, block_size=32):
    from onnxruntime.quantization import matmul_nbits_quantizer as mq
    cls = getattr(mq, "MatMulNBitsQuantizer", None) or getattr(mq, "MatMul4BitsQuantizer")
    q = cls(onnx.load(src), block_size=block_size, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(dst, False)


QUANT = {
    "fp16": _fp16,
    "int8": lambda s, d: _qdyn(s, d, QuantType.QInt8),
    "int8pc": lambda s, d: _qdyn(s, d, QuantType.QInt8, per_channel=True),
    "uint8": lambda s, d: _qdyn(s, d, QuantType.QUInt8),
    "int4": _int4,
}


def _preprocess(src, tmp):
    """Tiền xử lý trước khi lượng tử (gấp hằng, suy luận shape) — onnxruntime khuyến nghị. Lỗi thì dùng file gốc."""
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(src, tmp, skip_symbolic_shape=True)
        return tmp, True
    except Exception as e:
        print(f"[warn] tiền xử lý {os.path.basename(src)} lỗi, dùng file gốc: {repr(e)[:160]}")
        return src, False


def build_variant(v, kind, out, pre):
    """Tạo các file {graph}.{v}.onnx từ {graph}.fp32.onnx. Trả về True nếu đã tiền xử lý."""
    used = False
    for g in GRAPHS[kind]:
        src, dst = f"{out}/{g}.fp32.onnx", f"{out}/{g}.{v}.onnx"
        tmp = f"{out}/{g}.pre.onnx"
        base, did = _preprocess(src, tmp) if pre else (src, False)
        try:
            QUANT[v](base, dst)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        used = used or did
    return used


# ---------------- tham chiếu PyTorch + kiểm tra ----------------
@torch.no_grad()
def torch_refs(model, sp, tags, ml, sents):
    ban, refs = [tags[l] for l in LANGS], []
    for text, to in sents:
        src_ids = [tags[to]] + sp.encode(text)[: ml - 3] + [EOS]
        src = torch.tensor([src_ids])
        row = greedy(model, src, ban, min(ml, len(src_ids) * 2 + 10))[0].tolist()
        row = [t for t in (row[: row.index(EOS)] if EOS in row else row) if t != PAD]
        seq_in = [BOS] + row  # đầu vào decoder khi teacher forcing; nhãn là row + [EOS]
        mem, smask = model.encode(src)
        lg = model.decode(torch.tensor([seq_in]), mem, smask)[0].numpy()
        refs.append({"text": text, "to": to, "src_ids": src_ids, "seq_in": seq_in, "hyp": sp.decode(row), "logits": lg})
    return refs


def _tf_plain(tr, src_ids, seq_in):
    src = np.array([src_ids], dtype=np.int64)
    mem = tr.enc.run(None, {"src_ids": src})[0]
    return np.stack([tr.dec.run(None, {"tgt_ids": np.array([seq_in[:t + 1]], dtype=np.int64), "memory": mem, "src_ids": src})[0][0]
                     for t in range(len(seq_in))])


def _tf_kv(tr, src_ids, seq_in):
    c = tr.cfg
    L, h = c["dec_layers"], c["heads"]
    dk = c["d_model"] // h
    names = [o.name for o in tr.enc.get_outputs()]
    enc = dict(zip(names, tr.enc.run(None, {"src_ids": np.array([src_ids], dtype=np.int64)})))
    fixed = {"smask": enc["smask"]}
    for i in range(L):
        fixed[f"cross_k_{i}"], fixed[f"cross_v_{i}"] = enc[f"cross_k_{i}"], enc[f"cross_v_{i}"]
    past, out = [np.zeros((1, h, 0, dk), np.float32) for _ in range(2 * L)], []
    for t, tok in enumerate(seq_in):
        feed = dict(fixed, tok=np.array([[tok]], np.int64), step=np.array([t], np.int64))
        for i in range(L):
            feed[f"past_k_{i}"], feed[f"past_v_{i}"] = past[2 * i], past[2 * i + 1]
        res = tr.dec.run(None, feed)
        past = list(res[1:])
        out.append(res[0][0])
    return np.stack(out)


def check_variant(out, v, kind, refs, chrf):
    names = GRAPHS[kind]
    tr = OnnxTranslator(out, v, kv=(kind == "kv"))
    t0 = time.time()
    hyp = [tr.sp.decode(tr.translate_ids(r["src_ids"])) for r in refs]
    ms = (time.time() - t0) / len(refs) * 1000
    tf = _tf_kv if kind == "kv" else _tf_plain
    agree = n = 0
    max_abs, rel = 0.0, []
    for r in refs:
        a, b = r["logits"], tf(tr, r["src_ids"], r["seq_in"])
        agree += int((a.argmax(-1) == b.argmax(-1)).sum()); n += len(a)
        d = np.abs(a - b)
        max_abs = max(max_abs, float(d.max())); rel.append(float(d.mean() / (a.std() + 1e-9)))
    top1 = agree / max(n, 1)
    return {"mb": size_mb(out, names, v), "ms_per_sentence": round(ms, 1), "top1_agree": round(top1, 4),
            "mean_rel_err": round(float(np.mean(rel)), 5), "max_abs_logit_diff": round(max_abs, 4),
            "chrf_vs_torch": round(chrf.corpus_score(hyp, [[r["hyp"] for r in refs]]).score, 2),
            "exact_match": round(sum(h == r["hyp"] for h, r in zip(hyp, refs)) / len(refs), 3),
            "ok": bool(top1 >= THRESH[v])}


def size_mb(out, names, v):
    return round(sum(os.path.getsize(f"{out}/{n}.{v}.onnx") for n in names) / 1e6, 1)


def render_release(report):
    L = [f"Tiny-Translate `{report['version']}` · step {report['step']} · KV-cache: {'có' if report['kv_cache_ok'] else 'không (dùng bản cũ)'}", "",
         "| Bản | Mô tả | MB | ms/câu (2 luồng, runner) | % token khớp PyTorch | Đạt |", "|---|---|---|---|---|---|"]
    for v, info in report["variants"].items():
        k = info.get("used_kind")
        r = info.get(k) if k else None
        if r and "error" not in r:
            L.append(f"| {v} | {DESC[v]} | {r['mb']} | {r['ms_per_sentence']} | {r['top1_agree']:.1%} | {'✅' if r['ok'] else '⚠️'} |")
        else:
            err = (info.get("plain", {}) or {}).get("error") or (info.get("kv", {}) or {}).get("error") or "không tạo được"
            L.append(f"| {v} | {DESC[v]} | - | - | - | ❌ {err[:70]} |")
    L += ["", "% token khớp = tỉ lệ vị trí mà token top-1 của ONNX trùng PyTorch khi cho cùng chuỗi (teacher forcing). "
              "Ngưỡng 'Đạt' là kinh nghiệm. ms/câu đo trên x86 runner, chỉ để so sánh tương đối.", "",
          "```json", json.dumps(report, indent=2, ensure_ascii=False), "```"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--out", default="out")
    ap.add_argument("--version", required=True)
    ap.add_argument("--variants", default="all", help="vd fp32,int8,int4 hoặc all")
    ap.add_argument("--config", default="config/config.yml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    want = ALL_VARIANTS if a.variants.strip() in ("", "all") else [x.strip() for x in a.variants.split(",") if x.strip()]
    bad = [v for v in want if v not in ALL_VARIANTS]
    if bad:
        raise SystemExit(f"Biến thể không hợp lệ: {bad}. Hợp lệ: {ALL_VARIANTS}")
    if "fp32" not in want:
        want = ["fp32"] + want
    pre = cfg["export"].get("preprocess", True)
    shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)
    torch.set_num_threads(os.cpu_count() or 2)
    model, ck = load_ema(a.ckpt)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
    shutil.copy(f"{a.data}/spm.model", f"{a.out}/spm.model")
    base_cfg = {"version": a.version, "step": ck["step"], "languages": LANGS, "names": NAMES, "tags": tags,
                "pad": PAD, "unk": UNK, "bos": BOS, "eos": EOS, "max_len": ml, "d_model": ck["mcfg"]["d_model"],
                "heads": ck["mcfg"]["heads"], "dec_layers": ck["mcfg"]["dec_layers"], "vocab": ck["vocab"],
                "kv_cache": False,
                "usage": "src = [tags[target]] + spm.encode(text) + [eos]; decoder bắt đầu bằng bos"}
    json.dump(base_cfg, open(f"{a.out}/config.json", "w"), indent=2, ensure_ascii=False)

    opset = cfg["export"]["opset"]
    export_plain(model, a.out, opset)  # nếu bước này lỗi thì dừng: không có gì để giao
    kinds = ["plain"]
    try:
        export_kv(model, a.out, opset)
        kinds.append("kv")
    except Exception as e:  # bản KV lỗi thì vẫn giao bản cũ
        print("[warn] export KV-cache thất bại:", repr(e))

    # câu kiểm tra: tối đa 3 câu mỗi ngôn ngữ đích
    sents, per = [], {}
    for line in open(f"{a.data}/test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if per.get(r["b_lang"], 0) < 3:
            per[r["b_lang"]] = per.get(r["b_lang"], 0) + 1
            sents.append((r["a"], r["b_lang"]))
    model.eval()  # phòng hờ: bảo đảm tắt dropout trước khi lấy logit tham chiếu
    assert not model.training and all(not m.training for m in model.modules()), "model vẫn ở chế độ train"
    refs = torch_refs(model, sp, tags, ml, sents)
    chrf = CHRF()
    report = {"version": a.version, "step": ck["step"], "n_check": len(refs), "kv_built": "kv" in kinds,
              "preprocess": pre, "variants": {v: {} for v in want}}

    for v in want:
        for kind in kinds:
            info = report["variants"][v]
            try:
                used_pre = False
                if v != "fp32":
                    used_pre = build_variant(v, kind, a.out, pre)
                r = check_variant(a.out, v, kind, refs, chrf)
                if v != "fp32" and not r["ok"] and used_pre:  # thử lại không tiền xử lý, giữ bản tốt hơn
                    r1 = r
                    build_variant(v, kind, a.out, False)
                    r2 = check_variant(a.out, v, kind, refs, chrf)
                    if r2["top1_agree"] >= r1["top1_agree"]:
                        r, used_pre = r2, False
                    else:
                        build_variant(v, kind, a.out, True)
                r["preprocessed"] = used_pre
                info[kind] = r
                print(f"[{kind}] {v}: {r['mb']} MB · {r['ms_per_sentence']} ms · top1 {r['top1_agree']:.1%} · "
                      f"{'đạt' if r['ok'] else 'KHÔNG đạt ngưỡng'}")
            except Exception as e:  # một biến thể lỗi không làm hỏng cả lần export
                info[kind] = {"error": repr(e)[:300]}
                print(f"[warn] {kind}/{v} lỗi: {repr(e)[:300]}")
                for g in GRAPHS[kind]:
                    f = f"{a.out}/{g}.{v}.onnx"
                    if v != "fp32" and os.path.exists(f):
                        os.remove(f)

    fp = report["variants"]["fp32"]
    if "error" in fp.get("plain", {"error": "thiếu"}) or fp["plain"]["top1_agree"] < 0.9:
        json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit("ONNX fp32 (bản cũ) hỏng hoặc lệch PyTorch quá nhiều (<90% token khớp) — export có lỗi thật.")
    if fp["plain"]["top1_agree"] < THRESH["fp32"]:
        print(f"[warn] fp32 chỉ khớp {fp['plain']['top1_agree']:.1%} token top-1 — kiểm tra thêm (có thể do các logit sát nhau ở model còn non).")
    kvf = fp.get("kv", {})
    kv_ok = "kv" in kinds and "error" not in kvf and kvf.get("top1_agree", 0) >= THRESH["fp32"]
    report["kv_cache_ok"] = bool(kv_ok)

    # mỗi biến thể dùng KV-cache nếu đạt, không thì bản cũ
    for v, info in report["variants"].items():
        kv_r, pl_r = info.get("kv"), info.get("plain")
        if kv_ok and kv_r and "error" not in kv_r and kv_r["ok"]:
            info["used_kind"] = "kv"
        elif pl_r and "error" not in pl_r:
            info["used_kind"] = "plain"
    okv = [v for v, i in report["variants"].items() if i.get("used_kind") and i[i["used_kind"]]["ok"]]
    report["recommended"] = next((v for v in ("int8pc", "int8", "uint8", "fp16", "fp32") if v in okv), "fp32")
    json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2, ensure_ascii=False)

    # --- đóng gói: một zip cho mỗi biến thể dùng được (+ bản dự phòng không cache cho fp32/int8) ---
    def pack(name, v, kind):
        names = GRAPHS[kind]
        verified = {k: report["variants"][v][kind][k] for k in ("top1_agree", "mean_rel_err", "ok", "mb")}
        with zipfile.ZipFile(f"{a.out}/{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                z.write(f"{a.out}/{n}.{v}.onnx", f"{n}.{v}.onnx")
            z.write(f"{a.out}/spm.model", "spm.model")
            z.writestr("config.json", json.dumps({**base_cfg, "kv_cache": kind == "kv", "variant": v, "verified": verified},
                                                 indent=2, ensure_ascii=False))
    for v, info in report["variants"].items():
        if info.get("used_kind"):
            pack(f"tiny-translate-{v}", v, info["used_kind"])
    for v in ("fp32", "int8"):
        i = report["variants"].get(v, {})
        if i.get("used_kind") == "kv" and i.get("plain") and "error" not in i["plain"]:
            pack(f"tiny-translate-{v}-nocache", v, "plain")
    text = render_release(report)
    open(f"{a.out}/RELEASE.md", "w", encoding="utf-8").write(text)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
