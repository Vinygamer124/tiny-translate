"""Xuất encoder + decoder ra ONNX (fp32 và int8), kiểm tra độ lệch so với PyTorch, đóng gói zip."""
import argparse
import json
import os
import shutil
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


class Enc(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, src_ids):
        return self.m.encode(src_ids)[0]


class Dec(nn.Module):
    """Không dùng KV-cache (bản 1): mỗi bước tính lại cả chuỗi; chỉ trả logits của vị trí cuối."""

    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, tgt_ids, memory, src_ids):
        smask = (src_ids == PAD)[:, None, None, :].to(torch.float32) * -1e4
        return self.m.decode(tgt_ids, memory, smask)[:, -1, :]


def export(model, out, opset):
    src = torch.randint(4, 100, (2, 9)); src[1, 6:] = PAD
    tgt = torch.randint(4, 100, (2, 5))
    mem = Enc(model)(src)
    kw = {"dynamo": False}
    def run(mod, args, path, ins, outs, dyn):
        try:
            torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                              opset_version=opset, **kw)
        except TypeError:  # torch cũ không có tham số dynamo
            torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn,
                              opset_version=opset)
    run(Enc(model), (src,), f"{out}/encoder.fp32.onnx", ["src_ids"], ["memory"],
        {"src_ids": {0: "B", 1: "S"}, "memory": {0: "B", 1: "S"}})
    run(Dec(model), (tgt, mem, src), f"{out}/decoder.fp32.onnx", ["tgt_ids", "memory", "src_ids"], ["logits"],
        {"tgt_ids": {0: "B", 1: "T"}, "memory": {0: "B", 1: "S"}, "src_ids": {0: "B", 1: "S"}, "logits": {0: "B"}})
    for n in ("encoder", "decoder"):
        onnx.checker.check_model(f"{out}/{n}.fp32.onnx")
        try:
            quantize_dynamic(f"{out}/{n}.fp32.onnx", f"{out}/{n}.int8.onnx", weight_type=QuantType.QInt8,
                             extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT})
        except TypeError:
            quantize_dynamic(f"{out}/{n}.fp32.onnx", f"{out}/{n}.int8.onnx", weight_type=QuantType.QInt8)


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
    model, ck = load_ema(a.ckpt)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags = tag_ids(sp)
    shutil.copy(f"{a.data}/spm.model", f"{a.out}/spm.model")
    export(model, a.out, cfg["export"]["opset"])
    json.dump({"version": a.version, "step": ck["step"], "languages": LANGS, "names": NAMES, "tags": tags,
               "pad": PAD, "unk": UNK, "bos": BOS, "eos": EOS, "max_len": ck["mcfg"]["max_len"],
               "d_model": ck["mcfg"]["d_model"], "vocab": ck["vocab"],
               "usage": "src = [tags[target]] + spm.encode(text) + [eos]; decoder bắt đầu bằng bos"},
              open(f"{a.out}/config.json", "w"), indent=2, ensure_ascii=False)

    # --- kiểm tra: ONNX (fp32/int8) so với PyTorch trên vài câu test ---
    sents = []
    for line in open(f"{a.data}/test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if len([s for s in sents if s[2] == r["b_lang"]]) < 3:
            sents.append((r["a"], "en", r["b_lang"]))
    ban, ml = [tags[l] for l in LANGS], ck["mcfg"]["max_len"]
    ref = []
    for text, _, to in sents:
        ids = torch.tensor([[tags[to]] + sp.encode(text)[: ml - 3] + [EOS]])
        row = greedy(model, ids, ban, min(ml, ids.size(1) * 2 + 10))[0].tolist()
        row = row[: row.index(EOS)] if EOS in row else row
        ref.append(sp.decode([t for t in row if t != PAD]))
    chrf, report = CHRF(), {"version": a.version, "step": ck["step"], "n_check": len(sents)}
    for variant in ("fp32", "int8"):
        tr = OnnxTranslator(a.out, variant)
        hyp = [tr.translate(t, to) for t, _, to in sents]
        report[f"{variant}_chrf_vs_torch"] = round(chrf.corpus_score(hyp, [ref]).score, 2)
        report[f"{variant}_exact_match"] = round(sum(h == r for h, r in zip(hyp, ref)) / len(ref), 3)
        report[f"{variant}_mb"] = round(sum(os.path.getsize(f"{a.out}/{n}.{variant}.onnx") for n in ("encoder", "decoder")) / 1e6, 1)
    report["recommended"] = "int8" if report["int8_chrf_vs_torch"] >= 85 else "fp32"
    json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))
    if report["fp32_chrf_vs_torch"] < 95:
        raise SystemExit("ONNX fp32 lệch PyTorch quá nhiều — export có lỗi.")

    for v in ("int8", "fp32"):
        with zipfile.ZipFile(f"{a.out}/tiny-translate-{v}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for n in (f"encoder.{v}.onnx", f"decoder.{v}.onnx", "spm.model", "config.json"):
                z.write(f"{a.out}/{n}", n)
    with open(f"{a.out}/RELEASE.md", "w", encoding="utf-8") as f:
        f.write(f"Tiny-Translate `{a.version}` · step {ck['step']}\n\n```json\n{json.dumps(report, indent=2)}\n```\n")


if __name__ == "__main__":
    main()
