"""Transformer encoder-decoder siêu nhỏ, viết tay (attention = matmul + softmax) để export ONNX sạch.
- 1 bộ embedding dùng chung cho encoder / decoder / lớp output (weight tying).
- Ngôn ngữ đích được chỉ định bằng token <2xx> ở ĐẦU câu nguồn; encoder không cần biết ngôn ngữ nguồn.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import BOS, EOS, PAD, UNK

NEG = -1e4  # dùng số âm hữu hạn (an toàn cho int8 / fp16) thay vì -inf


class MHA(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.h, self.dk = h, d // h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(p)

    def forward(self, x, mem, mask):
        B, Tq, _ = x.shape
        Tk = mem.shape[1]
        q = self.q(x).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.k(mem).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.v(mem).view(B, Tk, self.h, self.dk).transpose(1, 2)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        if mask is not None:
            a = a + mask
        a = self.drop(torch.softmax(a, dim=-1))
        return self.o((a @ v).transpose(1, 2).reshape(B, Tq, -1))


class FFN(nn.Module):
    def __init__(self, d, f, p):
        super().__init__()
        self.a, self.b, self.drop = nn.Linear(d, f), nn.Linear(f, d), nn.Dropout(p)

    def forward(self, x):
        return self.b(self.drop(F.relu(self.a(x))))


class EncLayer(nn.Module):
    def __init__(self, d, h, f, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att, self.ff, self.dr = MHA(d, h, p), FFN(d, f, p), nn.Dropout(p)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.dr(self.att(h, h, mask))
        return x + self.dr(self.ff(self.ln2(x)))


class DecLayer(nn.Module):
    def __init__(self, d, h, f, p):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att, self.cross, self.ff, self.dr = MHA(d, h, p), MHA(d, h, p), FFN(d, f, p), nn.Dropout(p)

    def forward(self, x, mem, smask, cmask):
        h = self.ln1(x)
        x = x + self.dr(self.self_att(h, h, cmask))
        x = x + self.dr(self.cross(self.ln2(x), mem, smask))
        return x + self.dr(self.ff(self.ln3(x)))


class TinyTransformer(nn.Module):
    def __init__(self, vocab, d_model=256, heads=4, ffn=1024, enc_layers=5, dec_layers=3,
                 dropout=0.1, max_len=128):
        super().__init__()
        self.d = d_model
        self.emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0, d_model ** -0.5)
        self.drop = nn.Dropout(dropout)
        self.enc = nn.ModuleList(EncLayer(d_model, heads, ffn, dropout) for _ in range(enc_layers))
        self.dec = nn.ModuleList(DecLayer(d_model, heads, ffn, dropout) for _ in range(dec_layers))
        self.enc_ln, self.dec_ln = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        pos = torch.arange(max_len + 64).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len + 64, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        for n, p in self.named_parameters():
            if p.dim() > 1 and not n.startswith("emb"):
                nn.init.xavier_uniform_(p)

    def _embed(self, ids):
        return self.drop(self.emb(ids) * math.sqrt(self.d) + self.pe[: ids.size(1)])

    def encode(self, src):
        smask = (src == PAD)[:, None, None, :].to(torch.float32) * NEG
        x = self._embed(src)
        for l in self.enc:
            x = l(x, smask)
        return self.enc_ln(x), smask

    def decode(self, tgt, mem, smask):
        T = tgt.size(1)
        idx = torch.arange(T)
        causal = (idx[None, :] > idx[:, None]).to(torch.float32)[None, None] * NEG
        x = self._embed(tgt)
        for l in self.dec:
            x = l(x, mem, smask, causal)
        return F.linear(self.dec_ln(x), self.emb.weight)

    # ---------- giải mã từng bước với KV-cache (export ONNX / chạy trên điện thoại) ----------
    # Không thêm tham số nào: checkpoint đang train dùng được nguyên vẹn.
    def cross_kv(self, mem):
        """K,V của cross-attention: chỉ tính 1 lần cho mỗi câu nguồn."""
        B, S, _ = mem.shape
        out = []
        for l in self.dec:
            a = l.cross
            out.append((a.k(mem).view(B, S, a.h, a.dk).transpose(1, 2),
                        a.v(mem).view(B, S, a.h, a.dk).transpose(1, 2)))
        return out

    def decode_step(self, tok, step, past, cross, smask):
        """tok (B,1); step (1,) = vị trí token; past/cross: list (k,v) mỗi tầng decoder.
        Trả về (logits (B,V), past mới)."""
        B = tok.size(0)
        x = self.emb(tok) * math.sqrt(self.d) + self.pe.index_select(0, step)[None]
        new = []
        for l, (pk, pv), (ck, cv) in zip(self.dec, past, cross):
            a = l.self_att
            h = l.ln1(x)
            q = a.q(h).view(B, 1, a.h, a.dk).transpose(1, 2)
            k = torch.cat([pk, a.k(h).view(B, 1, a.h, a.dk).transpose(1, 2)], 2)
            v = torch.cat([pv, a.v(h).view(B, 1, a.h, a.dk).transpose(1, 2)], 2)
            att = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(a.dk), dim=-1)
            x = x + a.o((att @ v).transpose(1, 2).reshape(B, 1, -1))
            c = l.cross
            q = c.q(l.ln2(x)).view(B, 1, c.h, c.dk).transpose(1, 2)
            att = torch.softmax((q @ ck.transpose(-1, -2)) / math.sqrt(c.dk) + smask, dim=-1)
            x = x + c.o((att @ cv).transpose(1, 2).reshape(B, 1, -1))
            x = x + l.ff(l.ln3(x))
            new.append((k, v))
        return F.linear(self.dec_ln(x), self.emb.weight)[:, 0], new

    def forward(self, src, tgt_in):
        mem, smask = self.encode(src)
        return self.decode(tgt_in, mem, smask)


def build(vocab, mcfg):
    return TinyTransformer(vocab, mcfg["d_model"], mcfg["heads"], mcfg["ffn"], mcfg["enc_layers"],
                           mcfg["dec_layers"], mcfg["dropout"], mcfg["max_len"])


def load_ema(path, vocab=None):
    """Nạp checkpoint và thay trọng số bằng EMA (nếu có). Trả về (model, ckpt)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(ck["vocab"], ck["mcfg"])
    m.load_state_dict(ck["model"])
    if ck.get("ema"):
        for p, e in zip(m.parameters(), ck["ema"]):
            p.data.copy_(e)
    return m.eval(), ck


@torch.no_grad()
def greedy(model, src, ban_ids, max_new):
    mem, smask = model.encode(src)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long)
    done = torch.zeros(B, dtype=torch.bool)
    for _ in range(max_new):
        logits = model.decode(ys, mem, smask)[:, -1]
        logits[:, [PAD, UNK, BOS] + list(ban_ids)] = -1e9
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        ys = torch.cat([ys, nxt[:, None]], 1)
        done |= nxt == EOS
        if bool(done.all()):
            break
    return ys[:, 1:]
