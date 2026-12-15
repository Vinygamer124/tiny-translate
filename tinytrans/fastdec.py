"""Giải mã greedy CÓ KV-CACHE bằng PyTorch (dùng chung cho benchmark điện thoại, tinh chỉnh và test 200 văn bản).
Nhanh hơn nhiều so với model.greedy (tính lại cả chuỗi mỗi bước): mỗi bước chỉ xử lý 1 token, cùng phép toán với bản ONNX KV-cache."""
import torch

from .common import BOS, EOS, LANGS, PAD, UNK


@torch.no_grad()
def greedy_kv(model, src, ban_ids, max_new):
    """src (B,S) đã pad bằng PAD. Trả về (B,T) id token (không có BOS; sau EOS là PAD)."""
    mem, smask = model.encode(src)
    cross = model.cross_kv(mem)
    B = src.size(0)
    a = model.dec[0].self_att
    past = [(torch.zeros(B, a.h, 0, a.dk), torch.zeros(B, a.h, 0, a.dk)) for _ in model.dec]
    ban = [PAD, UNK, BOS] + list(ban_ids)
    tok = torch.full((B, 1), BOS, dtype=torch.long)
    done = torch.zeros(B, dtype=torch.bool)
    out = []
    for t in range(max_new):
        logits, past = model.decode_step(tok, torch.tensor([t]), past, cross, smask)
        logits[:, ban] = -1e9
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt)
        done |= nxt == EOS
        if bool(done.all()):
            break
        tok = nxt[:, None]
    return torch.stack(out, 1) if out else torch.zeros(B, 0, dtype=torch.long)


def translate_kv(model, sp, tags, texts, tgt, max_len, bs=48):
    """Cùng chữ ký/giá trị trả về như evaluate.translate_ex: (bản dịch, id thô trước EOS, có chạm giới hạn mà không có EOS không)."""
    ban = [tags[l] for l in LANGS]
    enc = [[tags[tgt]] + sp.encode(t)[: max_len - 3] + [EOS] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out, rows, cut = [None] * len(enc), [None] * len(enc), [False] * len(enc)
    for k in range(0, len(order), bs):
        J = order[k:k + bs]
        L = max(len(enc[j]) for j in J)
        src = torch.tensor([enc[j] + [PAD] * (L - len(enc[j])) for j in J])
        ys = greedy_kv(model, src, ban, min(max_len, L * 2 + 10))
        for j, row in zip(J, ys.tolist()):
            cut[j] = EOS not in row
            row = row[: row.index(EOS)] if EOS in row else row
            row = [t for t in row if t != PAD]
            rows[j], out[j] = row, sp.decode(row)
    return out, rows, cut
