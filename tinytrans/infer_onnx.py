"""Suy luận bằng ONNX Runtime (tham chiếu để port sang Kotlin/Android).

    python -m tinytrans.infer_onnx --dir out/int8 --to vi "Hello, how are you?"

Hai kiểu đồ thị (config.json -> "kv_cache"):
  * true : encoder_kv + decoder_kv  (mỗi bước chỉ xử lý 1 token, cache K/V)  <- nhanh
  * false: encoder + decoder        (mỗi bước tính lại cả chuỗi)             <- dự phòng
"""
import argparse
import json

import numpy as np
import onnxruntime as ort
import sentencepiece as spm


class OnnxTranslator:
    def __init__(self, d, variant=None, kv=None, threads=2):
        self.cfg = json.load(open(f"{d}/config.json", encoding="utf-8"))
        self.kv = self.cfg.get("kv_cache", False) if kv is None else kv
        variant = variant or self.cfg.get("variant", "int8")
        self.sp = spm.SentencePieceProcessor(model_file=f"{d}/spm.model")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        e, dn = ("encoder_kv", "decoder_kv") if self.kv else ("encoder", "decoder")
        self.enc = ort.InferenceSession(f"{d}/{e}.{variant}.onnx", so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(f"{d}/{dn}.{variant}.onnx", so, providers=["CPUExecutionProvider"])
        c = self.cfg
        self.ban = [c["pad"], c["unk"], c["bos"]] + list(c["tags"].values())

    def _pick(self, lg):
        lg[self.ban] = -1e9
        return int(lg.argmax())

    def translate_ids(self, ids, max_new=None):
        c = self.cfg
        max_new = max_new or min(c["max_len"], 2 * len(ids) + 10)
        src = np.array([ids], dtype=np.int64)
        return self._run_kv(src, max_new) if self.kv else self._run_plain(src, max_new)

    def _run_plain(self, src, max_new):
        c = self.cfg
        mem = self.enc.run(None, {"src_ids": src})[0]
        ys = [c["bos"]]
        for _ in range(max_new):
            lg = self.dec.run(None, {"tgt_ids": np.array([ys], dtype=np.int64), "memory": mem, "src_ids": src})[0][0]
            nxt = self._pick(lg)
            if nxt == c["eos"]:
                break
            ys.append(nxt)
        return ys[1:]

    def _run_kv(self, src, max_new):
        c = self.cfg
        L, h = c["dec_layers"], c["heads"]
        dk = c["d_model"] // h
        names = [o.name for o in self.enc.get_outputs()]
        enc = dict(zip(names, self.enc.run(None, {"src_ids": src})))
        # đầu vào cố định cho mọi bước: smask + cross K/V
        fixed = {"smask": enc["smask"]}
        for i in range(L):
            fixed[f"cross_k_{i}"], fixed[f"cross_v_{i}"] = enc[f"cross_k_{i}"], enc[f"cross_v_{i}"]
        past = [np.zeros((1, h, 0, dk), np.float32) for _ in range(2 * L)]  # [k0,v0,k1,v1,...]
        tok, out = c["bos"], []
        for t in range(max_new):
            feed = dict(fixed, tok=np.array([[tok]], np.int64), step=np.array([t], np.int64))
            for i in range(L):
                feed[f"past_k_{i}"], feed[f"past_v_{i}"] = past[2 * i], past[2 * i + 1]
            res = self.dec.run(None, feed)
            past = list(res[1:])
            tok = self._pick(res[0][0])
            if tok == c["eos"]:
                break
            out.append(tok)
        return out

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
