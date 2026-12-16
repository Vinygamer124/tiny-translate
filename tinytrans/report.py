"""Bước 7 — báo cáo PDF có biểu đồ, so sánh với các lần huấn luyện trước.
HTML (biểu đồ matplotlib nhúng base64) -> PDF bằng Chromium để hiển thị đúng chữ 16 ngôn ngữ (Nhật/Hàn/Trung/Thái/Hindi/Ả Rập).
Không có Chromium thì dùng PDF dự phòng (chỉ biểu đồ + tóm tắt, không có mẫu dịch đa ngôn ngữ)."""
import base64
import html
import io
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGE_COLORS = {"review": "#b0566f", "gemini": "#8e6bbf", "clean": "#c9a227", "train": "#2f6fb0", "phone_bench": "#3a9d78", "tune": "#d1803b",
                "eval200": "#c0504d", "export": "#6d6d6d", "report": "#9aa5b1", "eval_set": "#b58be0"}
STAGE_NAMES = {"review": "Chấm lại 07", "gemini": "1 Gemini", "clean": "2 Clean", "train": "3 Huấn luyện", "phone_bench": "4 Benchmark ĐT", "tune": "5 Tinh chỉnh",
               "eval200": "6 Test 200 văn bản", "export": "xuất ONNX", "report": "7 Báo cáo", "eval_set": "sinh bộ test"}


def prepare_async():
    """Cài font đa ngôn ngữ + Chromium NGẦM ngay từ đầu đợt (không tính vào thời gian các bước khác)."""
    cmd = ("sudo apt-get update -qq && sudo apt-get install -y -qq fonts-noto-core fonts-noto-cjk fonts-noto-color-emoji >/dev/null 2>&1; "
           f"{sys.executable} -m playwright install --with-deps chromium >/dev/null 2>&1; echo done")
    try:
        return subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return None


def _b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        print(f"[warn] biểu đồ {fn.__name__} lỗi: {e!r}")
        return None


def _rounds(history, rec):
    return [h for h in history if h.get("round") != rec.get("round")] + [rec]


# ------------------------------------------------------------------ biểu đồ
def chart_time(rec, history):
    rs = _rounds(history, rec)[-8:]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rs) + 1.4))
    for y, r in enumerate(rs):
        left = 0
        for s in ("eval_set", "review", "gemini", "clean", "train", "phone_bench", "tune", "eval200", "export", "report"):
            v = (r.get("actual_min") or {}).get(s, 0)
            if v:
                ax.barh(y, v, left=left, color=STAGE_COLORS[s], label=STAGE_NAMES[s] if y == len(rs) - 1 or s not in ax.get_legend_handles_labels()[1] else None)
                left += v
    ax.set_yticks(range(len(rs)))
    ax.set_yticklabels([f"#{r.get('round')} ({r.get('budget_min')}p)" for r in rs])
    ax.set_xlabel("phút thực tế"); ax.set_title("Thời gian từng bước (máy tự chia, không cố định)")
    h, l = ax.get_legend_handles_labels()
    u = dict(zip(l, h))
    ax.legend(u.values(), u.keys(), fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _b64(fig)


def chart_gemini(rec, history):
    rs = _rounds(history, rec)[-10:]
    models = sorted({m for r in rs for m in ((r.get("gemini") or {}).get("per_model") or {})})
    if not models:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bottom = [0] * len(rs)
    for i, m in enumerate(models):
        vals = [((r.get("gemini") or {}).get("per_model", {}).get(m, {}) or {}).get("rows", 0) for r in rs]
        ax.bar(range(len(rs)), vals, bottom=bottom, label=m, color=["#8e6bbf", "#3a9d78", "#d1803b"][i % 3])
        bottom = [a + b for a, b in zip(bottom, vals)]
    for x, r in enumerate(rs):
        if any((v or {}).get("exhausted") for v in ((r.get("gemini") or {}).get("per_model") or {}).values()):
            ax.annotate("hết quota", (x, bottom[x]), ha="center", va="bottom", fontsize=7, color="#c0504d")
    ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"#{r.get('round')}" for r in rs])
    ax.set_ylabel("dòng dữ liệu sinh ra"); ax.set_title("Gemini: luân phiên flash / flash-lite"); ax.legend(fontsize=8)
    return _b64(fig)


def chart_loss(train_log, history, rec):
    pts = [(r["step"], r["valid_loss"]) for r in train_log if "valid_loss" in r]
    tl = [(r["step"], r["loss"]) for r in train_log if "loss" in r and "step" in r]
    if not pts and not tl:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.4))
    if tl:
        k = max(1, len(tl) // 400)
        ax.plot([x for x, _ in tl[::k]], [y for _, y in tl[::k]], color="#b9c7d6", lw=0.8, label="loss train (nhãn làm mượt)")
    if pts:
        ax.plot(*zip(*pts), color="#2f6fb0", marker="o", ms=2.5, lw=1.4, label="loss valid (EMA)")
    for r in _rounds(history, rec):
        if r.get("steps_end"):
            ax.axvline(r["steps_end"], color="#999", ls=":", lw=0.7)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_title("Đường huấn luyện qua các đợt (vạch chấm = hết một đợt)"); ax.legend(fontsize=8)
    return _b64(fig)


def chart_quality(eval_hist, history, rec):
    rs = [r for r in _rounds(history, rec) if r.get("q") is not None]
    if not eval_hist and not rs:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.4))
    if eval_hist:
        st = [e["step"] for e in eval_hist]
        ax.plot(st, [e["chrf_en_to_x"] for e in eval_hist], marker="o", ms=3, label="chrF en→X (mini-eval)", color="#2f6fb0")
        ax.plot(st, [e["chrf_x_to_en"] for e in eval_hist], marker="s", ms=3, label="chrF X→en (mini-eval)", color="#3a9d78")
    if rs:
        ax.plot([r.get("steps_end") or 0 for r in rs], [r["q"] for r in rs], marker="D", color="#c0504d", lw=1.6, label="điểm Q tổng hợp (mỗi đợt)")
    ax.set_xlabel("step"); ax.set_ylabel("chrF / Q"); ax.set_title("Chất lượng dịch theo thời gian"); ax.legend(fontsize=8)
    return _b64(fig)


def chart_lang(rec, history):
    ev = rec.get("eval200") or {}
    cur = {l: v.get("en2x_ref") for l, v in (ev.get("per_lang") or {}).items() if v.get("en2x_ref") is not None}
    if not cur:
        return None
    prev = None
    for h in reversed(history):
        if h.get("round") != rec.get("round") and (h.get("eval200") or {}).get("per_lang"):
            prev = {l: v.get("en2x_ref") for l, v in h["eval200"]["per_lang"].items()}
            break
    langs = sorted(cur, key=lambda l: cur[l])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = range(len(langs))
    ax.bar([i + 0.2 for i in x], [cur[l] for l in langs], width=0.4, label="đợt này", color="#2f6fb0")
    if prev:
        ax.bar([i - 0.2 for i in x], [prev.get(l) or 0 for l in langs], width=0.4, label="đợt trước", color="#b9c7d6")
    ax.set_xticks(list(x)); ax.set_xticklabels(langs); ax.set_ylabel("chrF en→X vs Gemini")
    ax.set_title("Chất lượng từng ngôn ngữ đích (200 văn bản)"); ax.legend(fontsize=8)
    return _b64(fig)


def chart_roundtrip(rec):
    ev = (rec.get("eval200") or {}).get("per_lang") or {}
    langs = sorted(ev)
    if not langs:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = range(len(langs))
    ax.bar([i - 0.2 for i in x], [ev[l].get("x2en_ref") or 0 for l in langs], width=0.4, label="X→en (đầu vào là bản Gemini)", color="#3a9d78")
    ax.bar([i + 0.2 for i in x], [ev[l].get("roundtrip") or 0 for l in langs], width=0.4, label="khứ hồi en→X→en", color="#d1803b")
    ax.set_xticks(list(x)); ax.set_xticklabels(langs); ax.set_ylabel("chrF so với câu gốc"); ax.set_title("Chiều ngược lại và khứ hồi"); ax.legend(fontsize=8)
    return _b64(fig)


def chart_heat(eval_hist):
    pts = [e for e in eval_hist if e.get("per_lang")][-12:]
    if len(pts) < 2:
        return None
    langs = sorted({l for e in pts for l in e["per_lang"]})
    data = [[(e["per_lang"].get(l) or {}).get("en2x", float("nan")) for e in pts] for l in langs]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(data, aspect="auto", cmap="YlGnBu")
    ax.set_yticks(range(len(langs))); ax.set_yticklabels(langs, fontsize=8)
    ax.set_xticks(range(len(pts))); ax.set_xticklabels([str(e["step"]) for e in pts], fontsize=7, rotation=45)
    fig.colorbar(im, ax=ax, label="chrF en→X"); ax.set_title("chrF en→X từng ngôn ngữ qua các lần đánh giá (step)")
    return _b64(fig)


def chart_phone(rec, history):
    ph = (rec.get("phone") or {}).get("profiles") or {}
    ok = {k: v for k, v in ph.items() if "ms_tb" in v}
    if not ok:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    names = list(ok)
    for j, (b, c) in enumerate((("ms_ngan", "#9bc4e2"), ("ms_vua", "#4f8fc0"), ("ms_dai", "#1f4e79"))):
        a1.bar([i + (j - 1) * 0.26 for i in range(len(names))], [(ok[n][b] or 0) * ok[n]["slowdown"] * ok[n]["fp32_penalty"] for n in names],
               width=0.26, label=["câu ngắn", "câu vừa", "câu dài"][j], color=c)
    a1.set_xticks(range(len(names))); a1.set_xticklabels(names); a1.set_ylabel("ms/câu (ước tính ĐT)"); a1.set_title("Độ trễ bản đầy đủ fp32"); a1.legend(fontsize=7)
    rs = [r for r in _rounds(history, rec) if (r.get("phone") or {}).get("profiles")]
    for n in names:
        a2.plot([f"#{r['round']}" for r in rs], [((r["phone"]["profiles"].get(n) or {}).get("score")) for r in rs], marker="o", label=n)
    a2.set_ylim(0, 105); a2.set_title("Điểm máy (0-100) qua các đợt"); a2.legend(fontsize=7)
    return _b64(fig)


def chart_pareto(rec):
    cs = [c for c in (rec.get("tune") or {}).get("candidates", []) if "chrf" in c]
    if not cs:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sel = rec["tune"].get("selected")
    for c in cs:
        s = 60 + 5 * (c.get("speed_score") or 50)
        ax.scatter(c["size_mb"], c["chrf"], s=s, color="#c0504d" if c["variant"] == sel else ("#2f6fb0" if c["acceptable"] else "#b9c7d6"),
                   edgecolor="k", zorder=3)
        ax.annotate(f"{c['variant']}\n{c['balance']:.0f}đ", (c["size_mb"], c["chrf"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("dung lượng gói (MB)"); ax.set_ylabel("chrF (bộ giữ riêng)")
    ax.set_title("Cân bằng kích thước / chất lượng (cỡ chấm = điểm tốc độ, đỏ = bản được chọn, xám = mất quá nhiều chất lượng)")
    ax.title.set_fontsize(8); ax.grid(alpha=0.3)
    return _b64(fig)


def chart_gate(rec):
    rows = (rec.get("gate") or {}).get("quality") or []
    rows = [r for r in rows if r.get("value") is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    for y, r in enumerate(rows):
        hib = r["key"] not in ("loop_rate",)
        thr = r["excellent"]
        ratio = (r["value"] / thr) if hib else (thr / max(r["value"], 1e-9))
        ax.barh(y, min(ratio, 1.3), color="#3a9d78" if r["level"] == "xuất sắc" else ("#d1b13b" if r["level"] == "tốt" else "#c0504d"))
        ax.text(min(ratio, 1.3) + 0.02, y, f"{r['value']} / ngưỡng xuất sắc {thr}", va="center", fontsize=7)
    ax.axvline(1.0, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["label"][:42] for r in rows], fontsize=7)
    ax.set_xlim(0, 1.9); ax.set_xlabel("tiến độ tới ngưỡng xuất sắc (1.0 = đạt)"); ax.set_title("Cổng chất lượng để xuất ONNX")
    return _b64(fig)


# ------------------------------------------------------------------ HTML
CSS = """@page{size:A4;margin:14mm 12mm}body{font-family:'Noto Sans','Noto Sans CJK JP','Noto Sans Thai','Noto Sans Devanagari','Noto Sans Arabic',sans-serif;font-size:10.5px;color:#1b2430;line-height:1.45}
h1{font-size:21px;margin:0 0 4px}h2{font-size:14px;border-bottom:2px solid #2f6fb0;padding-bottom:3px;margin:18px 0 8px;page-break-after:avoid}
table{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:9.5px}td,th{border:1px solid #d5dce4;padding:3px 6px;text-align:left;vertical-align:top}th{background:#eef3f8}
img{max-width:100%;page-break-inside:avoid}.box{border-radius:6px;padding:9px 12px;margin:8px 0}.ok{background:#e6f5ee;border:1px solid #3a9d78}.no{background:#fbeceb;border:1px solid #c0504d}
.mid{background:#fff7dc;border:1px solid #d1b13b}.muted{color:#6b7785;font-size:9px}.pb{page-break-before:always}.rtl{direction:rtl}"""


def _tbl(head, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def _img(png, cap=""):
    return f'<p><img src="data:image/png;base64,{base64.b64encode(png).decode()}"/><br><span class="muted">{html.escape(cap)}</span></p>' if png else ""


def _f(x, nd=1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else html.escape(str(x)))


def build_html(rec, history, train_log, eval_hist):
    d = rec.get("decision") or {}
    ex = rec.get("export") or {}
    exported = bool(ex.get("done"))
    cls = "ok" if exported else ("mid" if d.get("next") == "continue" else "no")
    head = (f"<h1>Tiny-Translate — Báo cáo đợt tự động #{rec.get('round')}</h1><div class='muted'>{html.escape(str(rec.get('date', '')))} · run {html.escape(str(rec.get('run_id', '')))} · "
            f"ngân sách {rec.get('budget_min')} phút · đợt nối #{rec.get('chain_round')} · chế độ huấn luyện: {rec.get('train_mode')}</div>")
    verdict = (f"<div class='box {cls}'><b>{'ĐÃ XUẤT ONNX' if exported else 'CHƯA XUẤT ONNX'}</b> — {html.escape(d.get('reason', ''))}"
               + (f"<br>Release: <b>{html.escape(str(ex.get('tag')))}</b> · bản khuyến nghị: <b>{html.escape(str(ex.get('recommended')))}</b>" if exported else "")
               + (f"<br>Lỗi xuất: {html.escape(str(ex.get('error')))}" if ex.get("error") else "")
               + f"<br><span class='muted'>{html.escape(' · '.join(d.get('why', [])))}</span></div>")
    m = rec.get("metrics") or {}
    summ = _tbl(["Chỉ số", "Đợt này", "Đợt trước", "Tốt nhất từ trước"], [
        [name, _f(m.get(k), 2), _f(((history[-1].get("metrics") or {}).get(k)) if history else None, 2),
         _f(max([(h.get("metrics") or {}).get(k) for h in history + [rec] if (h.get("metrics") or {}).get(k) is not None] or [None]), 2)]
        for k, name in (("opus_chrf", "chrF TB 30 hướng (OPUS)"), ("ref_chrf", "chrF vs tham chiếu Gemini (200 văn bản)"), ("roundtrip_chrf", "chrF khứ hồi"),
                        ("worst_ratio", "Ngôn ngữ yếu nhất / TB"), ("loop_rate", "Tỉ lệ lặp"), ("script_ok", "Đúng hệ chữ"))]
        + [["Điểm Q tổng hợp", _f(rec.get("q"), 2), _f(history[-1].get("q") if history else None, 2), _f(max([h.get("q") for h in history + [rec] if h.get("q") is not None] or [None]), 2)],
           ["Step (cuối đợt)", rec.get("steps_end"), history[-1].get("steps_end") if history else "-", "-"],
           ["Điểm điện thoại (0-100)", _f((rec.get("phone") or {}).get("phone_score")), _f(((history[-1].get("phone") or {}).get("phone_score")) if history else None), "-"]])
    # kế hoạch thời gian
    pl, act, stt = rec.get("plan") or {}, rec.get("actual_min") or {}, rec.get("stage_status") or {}
    trows = [[STAGE_NAMES.get(s, s), _f(act.get(s)), html.escape(str(stt.get(s, '-')))] for s in STAGE_COLORS if s in act or s in stt]
    plan_note = (f"Tổng {rec.get('budget_min')} phút, lề an toàn {_f(pl.get('margin'))}p, dự trữ phần đuôi {_f(pl.get('tail_total'))}p, trần Gemini {_f(pl.get('gemini_cap'))}p; "
                 f"huấn luyện chạy tới khi tới giờ phần đuôi (kỳ vọng ≥ {_f(pl.get('train_expected'))}p) — thời gian Gemini không dùng hết tự chảy sang huấn luyện. "
                 + html.escape(" ".join(pl.get("notes") or [])))
    g = rec.get("gemini") or {}
    grows = [[html.escape(mn), v.get("ok"), v.get("rows"), "hết quota ngày" if v.get("exhausted") else ("không dùng được" if v.get("dead") else "còn")] for mn, v in (g.get("per_model") or {}).items()]
    gtxt = (f"Dòng mới: <b>{g.get('rows', 0)}</b> · lý do dừng: {html.escape(str(g.get('stop', g.get('skipped_reason', '-'))))}"
            + (f" · dùng lại được từ <b>{html.escape(g['reset_gmt7'])}</b>" if g.get("reset_gmt7") else ""))
    # cổng
    gate = rec.get("gate") or {}
    qrows = [[html.escape(r["label"]), _f(r["value"], 3), r["good"], r["excellent"], r["level"]] for r in gate.get("quality", [])]
    brows = [[html.escape(r["label"]), _f(r["value"], 2), r["limit"], "✅" if r["ok"] else "❌"] for r in gate.get("balance", [])]
    # tune
    tn = rec.get("tune") or {}
    trs = [[c["variant"] + (" ⭐" if c["variant"] == tn.get("selected") else ""), c.get("chrf", "-"), c.get("drop", "-"), c.get("agree", "-"), c.get("size_mb", "-"),
            c.get("speed_score", "-"), c.get("balance", "-"), "✔" if c.get("acceptable") else ("—" if "chrf" not in c else "✗")] for c in tn.get("candidates", [])]
    # điện thoại
    ph = (rec.get("phone") or {}).get("profiles") or {}
    prs = [[html.escape(v.get("label", k)), _f(v.get("ms_tb"), 0), _f(v.get("est_ms"), 0), v.get("budget_ms"), _f(v.get("est_ram_mb"), 0), _f(v.get("lat_score")),
            _f(v.get("mem_score")), f"<b>{_f(v.get('score'))}</b>"] for k, v in ph.items() if "ms_tb" in v]
    # ngôn ngữ
    ev = rec.get("eval200") or {}
    lrows = [[l, _f(v.get("en2x_ref")), _f(v.get("x2en_ref")), _f(v.get("roundtrip")), _f(v.get("script_ok"), 2), _f(v.get("loop"), 2), v.get("n_ref")]
             for l, v in sorted((ev.get("per_lang") or {}).items())]
    srows = []
    for l, ss in (ev.get("samples") or {}).items():
        for s in ss[:2]:
            rtl = " class='rtl'" if l == "ar" else ""
            srows.append([l, html.escape(s.get("src", "")), f"<span{rtl}>{html.escape(s.get('ref') or '-')}</span>", f"<span{rtl}>{html.escape(s.get('hyp', ''))}</span>",
                          html.escape(s.get("back", "-"))])
    notes = rec.get("notes") or []
    out = [f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>", head, verdict, "<h2>1. Tóm tắt và so sánh với các đợt trước</h2>", summ,
           _img(_safe(chart_quality, eval_hist, history, rec), "Chất lượng qua thời gian"),
           _img(_safe(chart_loss, train_log, history, rec), "Loss qua các đợt"),
           "<h2 class='pb'>2. Chia thời gian của đợt này</h2>", f"<p>{plan_note}</p>", _tbl(["Bước", "Phút thực tế", "Trạng thái"], trows),
           _img(_safe(chart_time, rec, history), "So với các đợt trước"),
           "<h2>3. Gemini (bước 1)</h2>", f"<p>{gtxt}</p>", _tbl(["Model", "Số request OK", "Dòng sinh ra", "Tình trạng"], grows) if grows else "",
           _img(_safe(chart_gemini, rec, history), "Số dòng theo model"),
           "<h2 class='pb'>4. Benchmark điện thoại — bản đầy đủ fp32, không ONNX (bước 4)</h2>",
           "<p class='muted'>Đo thật trên runner x86 rồi nhân hệ số giả định cho từng hạng điện thoại; điểm liên tục = 0.65×điểm trễ + 0.35×điểm RAM (khác cách đạt/không đạt của benchmark int8).</p>",
           _tbl(["Hạng máy", "ms đo", "ms ước tính ĐT", "Ngân sách ms", "RAM ước tính (MB)", "Điểm trễ", "Điểm RAM", "Điểm máy"], prs) if prs else "<p>Chưa đo được.</p>",
           _img(_safe(chart_phone, rec, history), "Độ trễ theo độ dài câu và điểm qua các đợt"),
           "<h2 class='pb'>5. Tinh chỉnh cân bằng kích thước – hiệu suất – chất lượng (bước 5)</h2>",
           _tbl(["Phương án", "chrF", "Mất chrF", "Khớp fp32", "Gói (MB)", "Điểm tốc độ", "Điểm cân bằng", "Chấp nhận"], trs) if trs else "<p>Chưa chạy.</p>",
           _img(_safe(chart_pareto, rec), "Pareto"),
           "<h2 class='pb'>6. Test 200 văn bản × 15 ngôn ngữ, hai chiều (bước 6)</h2>",
           f"<p>Bộ test v{ev.get('set_version')} nguồn <b>{html.escape(str(ev.get('set_source')))}</b>, {ev.get('n_texts')} văn bản; ngôn ngữ đã đo: {len(ev.get('langs_tested') or [])}/15"
           f"{'' if ev.get('complete') else ' (chưa đủ — hết thời gian hoặc thiếu tham chiếu)'}.</p>",
           _tbl(["Ngôn ngữ", "en→X (vs Gemini)", "X→en", "Khứ hồi", "Đúng hệ chữ", "Lặp", "Số tham chiếu"], lrows) if lrows else "",
           _img(_safe(chart_lang, rec, history), ""), _img(_safe(chart_roundtrip, rec), ""), _img(_safe(chart_heat, eval_hist), ""),
           "<h2 class='pb'>7. Cổng quyết định xuất ONNX</h2>",
           _tbl(["Tiêu chí chất lượng", "Giá trị", "Ngưỡng tốt", "Ngưỡng xuất sắc", "Mức"], qrows) if qrows else "",
           _tbl(["Tiêu chí cân bằng (bản được chọn)", "Giá trị", "Giới hạn", "Đạt"], brows) if brows else "",
           _img(_safe(chart_gate, rec), ""),
           f"<p>Quyết định: <b>{html.escape(d.get('reason', ''))}</b> → {'nối đợt kế tiếp' if d.get('next') == 'continue' else 'dừng chuỗi'}"
           f"{' (đợt sau hạ learning rate)' if d.get('train_mode_next') == 'cooldown' else ''}. Ngôn ngữ ưu tiên cho đợt sau: {html.escape(', '.join(rec.get('focus_langs') or []) or 'không')}.</p>"]
    if notes:
        out.append("<h2>Ghi chú</h2><ul>" + "".join(f"<li>{html.escape(str(n))}</li>" for n in notes) + "</ul>")
    if srows:
        out += ["<h2 class='pb'>Phụ lục — mẫu dịch</h2>", _tbl(["Ngôn ngữ", "Câu gốc (EN)", "Tham chiếu Gemini", "Model dịch", "Dịch ngược về EN"], srows)]
    out.append("</body></html>")
    return "\n".join(out)


def _fallback_pdf(html_text, path, rec):
    from matplotlib.backends.backend_pdf import PdfPages
    import re
    pngs = [base64.b64decode(x) for x in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html_text)]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.text(0.06, 0.94, f"Tiny-Translate — đợt tự động #{rec.get('round')}", fontsize=16)
        d = rec.get("decision") or {}
        fig.text(0.06, 0.90, f"Quyết định: {d.get('reason', '')}"[:110], fontsize=9)
        fig.text(0.06, 0.87, f"Q = {rec.get('q')}   step = {rec.get('steps_end')}   (PDF dự phòng: không có Chromium)", fontsize=9)
        pdf.savefig(fig); plt.close(fig)
        for b in pngs:
            fig = plt.figure(figsize=(8.27, 11.69)); ax = fig.add_axes([0.04, 0.3, 0.92, 0.6]); ax.imshow(plt.imread(io.BytesIO(b))); ax.axis("off")
            pdf.savefig(fig); plt.close(fig)


def make_pdf(rec, history, train_log, eval_hist, out_dir, prep_proc=None, name="report"):
    os.makedirs(out_dir, exist_ok=True)
    html_text = build_html(rec, history, train_log, eval_hist)
    hp, pp = f"{out_dir}/{name}.html", f"{out_dir}/{name}.pdf"
    open(hp, "w", encoding="utf-8").write(html_text)
    if prep_proc is not None:
        try:
            prep_proc.wait(timeout=150)
        except Exception:
            pass
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.set_content(html_text, wait_until="load")
            pg.evaluate("() => document.fonts.ready.then(() => true)")
            pg.pdf(path=pp, format="A4", print_background=True, margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"})
            b.close()
        return pp, "chromium"
    except Exception as e:
        print(f"[warn] Chromium lỗi ({e!r}) — dùng PDF dự phòng")
        _fallback_pdf(html_text, pp, rec)
        return pp, "fallback"
