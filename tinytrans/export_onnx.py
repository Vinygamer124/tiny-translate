"""Xuất ONNX: (1) bản cũ encoder/decoder, (2) bản KV-cache encoder_kv/decoder_kv; fp32 + int8.
Tự kiểm tra từng bản so với PyTorch, đo ms/câu; bản KV lỗi thì tự rơi về bản cũ."""
import argparse
import json
import os
import shutil
import time
import zipfile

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
    try:
        torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                          opset_version=opset, dynamo=False)
    except TypeError:  # torch cũ không có tham số dynamo
        torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                          opset_version=opset)
    onnx.checker.check_model(path)


def _quant(src, dst):
    try:
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8,
                         extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT})
    except TypeError:
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)


def export_plain(model, out, opset):
    src = torch.randint(4, 100, (2, 9)); src[1, 6:] = PAD
    tgt = torch.randint(4, 100, (2, 5))
    mem = Enc(model)(src)
    _export(Enc(model), (src,), f"{out}/encoder.fp32.onnx", ["src_ids"], ["memory"],
            {"src_ids": {0: "B", 1: "S"}, "memory": {0: "B", 1: "S"}}, opset)
    _export(Dec(model), (tgt, mem, src), f"{out}/decoder.fp32.onnx", ["tgt_ids", "memory", "src_ids"], ["logits"],
            {"tgt_ids": {0: "B", 1: "T"}, "memory": {0: "B", 1: "S"}, "src_ids": {0: "B", 1: "S"}, "logits": {0: "B"}},
            opset)
    for n in ("encoder", "decoder"):
        _quant(f"{out}/{n}.fp32.onnx", f"{out}/{n}.int8.onnx")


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
    for n in ("encoder_kv", "decoder_kv"):
        _quant(f"{out}/{n}.fp32.onnx", f"{out}/{n}.int8.onnx")


def size_mb(out, names, v):
    return round(sum(os.path.getsize(f"{out}/{n}.{v}.onnx") for n in names) / 1e6, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--out", default="out")
    ap.add_argument("--version", required=True)
    ap.add_argument("--config", default="config/config.yml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)
    torch.set_num_threads(os.cpu_count() or 2)
    model, ck = load_ema(a.ckpt)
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
    export_plain(model, a.out, opset)
    kv_built = True
    try:
        export_kv(model, a.out, opset)
    except Exception as e:  # bản KV lỗi thì vẫn giao bản cũ
        kv_built = False
        print("[warn] export KV-cache thất bại:", repr(e))

    # --- kiểm tra so với PyTorch + đo tốc độ ---
    sents, per = [], {}
    for line in open(f"{a.data}/test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if per.get(r["b_lang"], 0) < 3:
            per[r["b_lang"]] = per.get(r["b_lang"], 0) + 1
            sents.append((r["a"], r["b_lang"]))
    ban, ref = [tags[l] for l in LANGS], []
    for text, to in sents:
        ids = torch.tensor([[tags[to]] + sp.encode(text)[: ml - 3] + [EOS]])
        row = greedy(model, ids, ban, min(ml, ids.size(1) * 2 + 10))[0].tolist()
        row = row[: row.index(EOS)] if EOS in row else row
        ref.append(sp.decode([t for t in row if t != PAD]))
    chrf = CHRF()
    report = {"version": a.version, "step": ck["step"], "n_check": len(sents)}
    kinds = [("plain", False)] + ([("kv", True)] if kv_built else [])
    for kind, kv in kinds:
        names = ("encoder_kv", "decoder_kv") if kv else ("encoder", "decoder")
        for v in ("fp32", "int8"):
            try:
                tr = OnnxTranslator(a.out, v, kv=kv)
                t0 = time.time()
                hyp = [tr.translate(t, to) for t, to in sents]
                report[f"{kind}_{v}_ms_per_sentence"] = round((time.time() - t0) / len(sents) * 1000, 1)
                report[f"{kind}_{v}_chrf_vs_torch"] = round(chrf.corpus_score(hyp, [ref]).score, 2)
                report[f"{kind}_{v}_exact_match"] = round(sum(h == r for h, r in zip(hyp, ref)) / len(ref), 3)
            except Exception as e:
                report[f"{kind}_{v}_error"] = repr(e)[:300]
            report[f"{kind}_{v}_mb"] = size_mb(a.out, names, v)
    if report.get("plain_fp32_chrf_vs_torch", 0) < 95:
        json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2)
        print(json.dumps(report, indent=2))
        raise SystemExit("ONNX fp32 (bản cũ) lệch PyTorch quá nhiều — export có lỗi.")
    kv_ok = kv_built and report.get("kv_fp32_chrf_vs_torch", 0) >= 95 and report.get("kv_int8_chrf_vs_torch", 0) >= 85
    report["kv_cache_ok"] = bool(kv_ok)
    report["recommended"] = "int8" if report["plain_int8_chrf_vs_torch"] >= 85 else "fp32"
    json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))

    # --- đóng gói: zip chính dùng KV-cache nếu đạt, kèm zip dự phòng không cache ---
    def pack(name, v, kv):
        files = [f"{n}.{v}.onnx" for n in (("encoder_kv", "decoder_kv") if kv else ("encoder", "decoder"))]
        with zipfile.ZipFile(f"{a.out}/{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in files + ["spm.model"]:
                z.write(f"{a.out}/{f}", f)
            z.writestr("config.json", json.dumps({**base_cfg, "kv_cache": kv}, indent=2, ensure_ascii=False))
    pack("tiny-translate-int8", "int8", kv_ok)
    pack("tiny-translate-fp32", "fp32", kv_ok)
    pack("tiny-translate-int8-nocache", "int8", False)
    with open(f"{a.out}/RELEASE.md", "w", encoding="utf-8") as f:
        f.write(f"Tiny-Translate `{a.version}` · step {ck['step']} · KV-cache: {'có' if kv_ok else 'không (dùng bản cũ)'}\n\n"
                f"```json\n{json.dumps(report, indent=2)}\n```\n")


if __name__ == "__main__":
    main()
