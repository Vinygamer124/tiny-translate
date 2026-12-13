"""Suy luận bằng ONNX Runtime (tham chiếu để port sang Kotlin/Android).

    python -m tinytrans.infer_onnx --dir out/int8 --to vi "Hello, how are you?"
"""
import argparse
import json

import numpy as np
import onnxruntime as ort
import sentencepiece as spm


class OnnxTranslator:
    def __init__(self, d, variant="int8"):
        self.cfg = json.load(open(f"{d}/config.json", encoding="utf-8"))
        self.sp = spm.SentencePieceProcessor(model_file=f"{d}/spm.model")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.enc = ort.InferenceSession(f"{d}/encoder.{variant}.onnx", so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(f"{d}/decoder.{variant}.onnx", so, providers=["CPUExecutionProvider"])
        c = self.cfg
        self.ban = [c["pad"], c["unk"], c["bos"]] + list(c["tags"].values())

    def translate_ids(self, ids, max_new=None):
        c = self.cfg
        src = np.array([ids], dtype=np.int64)
        mem = self.enc.run(None, {"src_ids": src})[0]
        max_new = max_new or min(c["max_len"], 2 * len(ids) + 10)
        ys = [c["bos"]]
        for _ in range(max_new):
            lg = self.dec.run(None, {"tgt_ids": np.array([ys], dtype=np.int64), "memory": mem, "src_ids": src})[0][0]
            lg[self.ban] = -1e9
            nxt = int(lg.argmax())
            if nxt == c["eos"]:
                break
            ys.append(nxt)
        return ys[1:]

    def translate(self, text, to):
        c = self.cfg
        ids = [c["tags"][to]] + self.sp.encode(text)[: c["max_len"] - 3] + [c["eos"]]
        return self.sp.decode(self.translate_ids(ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--variant", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--to", required=True)
    ap.add_argument("text")
    a = ap.parse_args()
    print(OnnxTranslator(a.dir, a.variant).translate(a.text, a.to))
