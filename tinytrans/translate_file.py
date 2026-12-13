"""Dịch một file .txt gồm nhiều cặp ngôn ngữ khác nhau và xuất bảng so sánh PNG để đánh giá bằng mắt.

Mỗi dòng:  en>vi: Hello world               dịch en -> vi
           en>vi: Hello || Xin chào         có bản tham chiếu sau ' || '
           en>*: Hello                      dịch sang cả 15 ngôn ngữ còn lại
Dòng trống hoặc bắt đầu bằng # bị bỏ qua.
"""
import argparse
import html
import json
import os
import re
import time

from .common import LANGS, NAMES

LINE = re.compile(r"^\s*([A-Za-z]{2})\s*(?:->|→|>)\s*([A-Za-z]{2}|\*|all)\s*[:：]\s*(.+?)\s*$")
HTML_LANG = {"zh": "zh-Hans"}

CSS = """
*{box-sizing:border-box} body{margin:0;padding:28px;background:#f4f5f8;color:#1b1d24;
font:17px/1.5 "Noto Sans","Noto Sans CJK JP","Noto Sans Thai","Noto Sans Arabic","Noto Sans Devanagari","Noto Color Emoji",sans-serif}
h1{margin:0 0 4px;font-size:24px} .meta{color:#5a6070;font-size:14px;margin-bottom:16px}
.err{background:#fde8e8;border:1px solid #f1aeae;color:#8a1f1f;padding:8px 12px;border-radius:8px;margin-bottom:12px;font-size:14px}
table{width:100%;border-collapse:separate;border-spacing:0 8px;table-layout:fixed}
td,th{padding:10px 14px;vertical-align:top;word-wrap:break-word;overflow-wrap:anywhere}
th{text-align:left;font-size:13px;color:#5a6070;font-weight:600;padding-bottom:0}
tr.r td{background:#fff} tr.r td:first-child{border-radius:10px 0 0 10px} tr.r td:last-child{border-radius:0 10px 10px 0}
td.n{width:42px;color:#9aa0ad;font-size:13px} td.d{width:150px;font-size:14px} td.d small{color:#6b7280}
td.o{background:#eef4ff!important;font-weight:500} td.f{color:#4b5563}
.b{display:inline-block;padding:1px 8px;border-radius:99px;background:#e8eaf0;font-weight:600;font-size:13px}
"""


def parse(path):
    items, errors = [], []
    for n, line in enumerate(open(path, encoding="utf-8-sig"), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = LINE.match(line)
        if not m:
            errors.append(f"dòng {n}: sai định dạng → {line.strip()[:60]}")
            continue
        s, t, body = m.group(1).lower(), m.group(2).lower(), m.group(3)
        text, _, ref = body.partition(" || ")
        if s not in LANGS:
            errors.append(f"dòng {n}: ngôn ngữ nguồn '{s}' không thuộc 16 ngôn ngữ")
            continue
        targets = [l for l in LANGS if l != s] if t in ("*", "all") else [t]
        for tg in targets:
            if tg not in LANGS:
                errors.append(f"dòng {n}: ngôn ngữ đích '{tg}' không thuộc 16 ngôn ngữ")
            elif tg == s:
                errors.append(f"dòng {n}: nguồn và đích trùng nhau ({s})")
            else:
                items.append({"line": n, "src": s, "tgt": tg, "text": text.strip(), "ref": ref.strip()})
    return items, errors


def run_checkpoint(items, a):
    import sentencepiece as spm
    import torch
    from .common import tag_ids
    from .evaluate import translate
    from .model import load_ema
    torch.set_num_threads(os.cpu_count() or 2)
    model, ck = load_ema(a.ckpt)
    sp = spm.SentencePieceProcessor(model_file=f"{a.data}/spm.model")
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
    by = {}
    for i, it in enumerate(items):
        by.setdefault(it["tgt"], []).append(i)
    t0 = time.time()
    for tgt, idx in by.items():
        for i, o in zip(idx, translate(model, sp, tags, [items[i]["text"] for i in idx], tgt, ml)):
            items[i]["out"] = o
    return (time.time() - t0) / len(items) * 1000, f"PyTorch checkpoint · step {ck['step']}"


def run_onnx(items, a):
    from .infer_onnx import OnnxTranslator
    tr = OnnxTranslator(a.onnx_dir, a.variant)
    cfg = tr.cfg
    t0 = time.time()
    for it in items:
        it["out"] = tr.translate(it["text"], it["tgt"])
    kind = "KV-cache" if tr.kv else "không cache"
    return (time.time() - t0) / len(items) * 1000, f"ONNX {a.variant} ({kind}) · v{cfg.get('version', '?')}"


def page_html(rows, start, title, meta, errors, show_ref):
    esc = html.escape
    head = "<tr><th>#</th><th>Hướng</th><th>Câu nguồn</th><th>Bản dịch của model</th>" + \
           ("<th>Tham chiếu</th>" if show_ref else "") + "</tr>"
    body = []
    for k, it in enumerate(rows, start):
        sl, tl = HTML_LANG.get(it["src"], it["src"]), HTML_LANG.get(it["tgt"], it["tgt"])
        body.append(
            f'<tr class="r"><td class="n">{k}</td>'
            f'<td class="d"><span class="b">{it["src"]} → {it["tgt"]}</span><br><small>{esc(NAMES[it["src"]])} → {esc(NAMES[it["tgt"]])}</small></td>'
            f'<td lang="{sl}" dir="auto">{esc(it["text"])}</td>'
            f'<td class="o" lang="{tl}" dir="auto">{esc(it.get("out", ""))}</td>'
            + (f'<td class="f" lang="{tl}" dir="auto">{esc(it["ref"])}</td>' if show_ref else "") + "</tr>")
    errs = "".join(f'<div class="err">{esc(e)}</div>' for e in errors)
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>'
            f'<h1>{esc(title)}</h1><div class="meta">{esc(meta)}</div>{errs}<table>{head}{"".join(body)}</table></body></html>')


def render_png(pages, out):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1500, "height": 900}, device_scale_factor=1.5)
        for k, h in enumerate(pages, 1):
            pg.set_content(h)
            pg.evaluate("() => document.fonts.ready.then(() => true)")
            pg.screenshot(path=f"{out}/translations_{k:02d}.png", full_page=True)
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples/pairs.txt")
    ap.add_argument("--source", choices=["checkpoint", "onnx"], default="checkpoint")
    ap.add_argument("--ckpt", default="ckpt/last.pt")
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--onnx-dir", default="onnx_model")
    ap.add_argument("--variant", default="int8")
    ap.add_argument("--out", default="translations")
    ap.add_argument("--rows-per-page", type=int, default=15)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items, errors = parse(a.input)
    for e in errors:
        print("[warn]", e)
    if not items:
        raise SystemExit("Không có cặp dịch hợp lệ trong file.")
    ms, desc = (run_checkpoint if a.source == "checkpoint" else run_onnx)(items, a)
    show_ref = any(it["ref"] for it in items)
    meta = f"{desc} · {len(items)} câu · trung bình {ms:.0f} ms/câu · file: {os.path.basename(a.input)}"
    chunks = [items[i:i + a.rows_per_page] for i in range(0, len(items), a.rows_per_page)]
    pages = [page_html(c, 1 + k * a.rows_per_page, "Tiny-Translate — đánh giá bản dịch", meta,
                       errors if k == 0 else [], show_ref) for k, c in enumerate(chunks)]
    json.dump(items, open(f"{a.out}/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(f"{a.out}/results.tsv", "w", encoding="utf-8") as f:
        f.write("src\ttgt\ttext\tmodel\tref\n")
        for it in items:
            f.write("\t".join([it["src"], it["tgt"], it["text"], it["out"], it["ref"]]) + "\n")
    for k, h in enumerate(pages, 1):
        open(f"{a.out}/translations_{k:02d}.html", "w", encoding="utf-8").write(h)
    if not a.no_png:
        render_png(pages, a.out)
    print(meta)


if __name__ == "__main__":
    main()
