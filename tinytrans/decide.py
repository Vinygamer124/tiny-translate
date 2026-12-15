"""Điểm tổng hợp, ngưỡng "tốt/xuất sắc", phát hiện bão hoà và quyết định xuất ONNX / nối đợt. THUẦN PYTHON."""


def composite_q(m):
    """Điểm chất lượng 0-100 để vẽ biểu đồ so sánh các đợt: TB(chrF OPUS, chrF tham chiếu Gemini, chrF khứ hồi) trừ phạt lỗi sinh."""
    parts = [x for x in (m.get("opus_chrf"), m.get("ref_chrf"), m.get("roundtrip_chrf")) if x is not None]
    if not parts:
        return None
    q = sum(parts) / len(parts)
    q -= 100.0 * (m.get("loop_rate") or 0.0)
    q -= 50.0 * (1.0 - (m.get("script_ok") if m.get("script_ok") is not None else 1.0))
    return round(q, 2)


QUALITY_CRITERIA = [  # (khoá, nhãn, higher_is_better)
    ("opus_chrf", "chrF TB 30 hướng (tập OPUS giữ riêng)", True),
    ("ref_chrf", "chrF so với bản dịch tham chiếu Gemini (200 văn bản, 2 chiều)", True),
    ("roundtrip_chrf", "chrF khứ hồi EN→X→EN", True),
    ("worst_ratio", "Ngôn ngữ yếu nhất / trung bình", True),
    ("loop_rate", "Tỉ lệ đầu ra bị lặp", False),
    ("script_ok", "Tỉ lệ đúng hệ chữ", True),
]


def evaluate_gate(m, gate, bal):
    """m: số đo chất lượng; gate: ngưỡng (config auto.gate); bal: số đo cân bằng kích thước/tốc độ của bản được chọn.
    Trả về dict có 'tier' (excellent/good/below), 'balance_ok' và danh sách từng tiêu chí để in vào báo cáo."""
    rows, all_good, all_exc, unmeasured = [], True, True, False
    for key, label, hib in QUALITY_CRITERIA:
        v = m.get(key)
        g, e = gate["good"][key], gate["excellent"][key]
        if v is None:
            rows.append({"key": key, "label": label, "value": None, "good": g, "excellent": e, "level": "chưa đo"})
            unmeasured = True
            all_exc = False
            all_good = False   # chưa đo thì không được coi là đạt
            continue
        ok_g = v >= g if hib else v <= g
        ok_e = v >= e if hib else v <= e
        all_good &= ok_g
        all_exc &= ok_e
        rows.append({"key": key, "label": label, "value": v, "good": g, "excellent": e,
                     "level": "xuất sắc" if ok_e else ("tốt" if ok_g else "chưa đạt")})
    tier = "excellent" if (all_exc and not unmeasured) else ("good" if all_good else "below")

    brows, balance_ok = [], True
    if bal:
        checks = [("size_mb", "Dung lượng gói (MB)", bal.get("size_mb"), gate["balance"]["size_budget_mb"], False),
                  ("drop", "Mất chrF khi lượng tử hoá", bal.get("drop"), gate["balance"]["max_drop"], False),
                  ("est_ms_weak", "Ước tính ms/câu máy yếu", bal.get("est_ms_weak"), gate["balance"]["budget_ms_weak"], False),
                  ("est_ms_mid", "Ước tính ms/câu máy tầm trung", bal.get("est_ms_mid"), gate["balance"]["budget_ms_mid"], False)]
        for k, label, v, thr, hib in checks:
            ok = (v is not None) and (v <= thr)
            balance_ok &= ok
            brows.append({"key": k, "label": label, "value": v, "limit": thr, "ok": ok})
    else:
        balance_ok = False
    return {"tier": tier, "quality": rows, "balance": brows, "balance_ok": bool(balance_ok)}


def plateau(history, min_steps=6000, eps=0.5):
    """Bão hoà: gom các đợt gần nhất cho tới khi đủ `min_steps` bước, nếu điểm Q tốt nhất trong cửa sổ không hơn
    điểm tốt nhất trước cửa sổ quá `eps` thì coi là bão hoà. Cần ít nhất 2 đợt trong cửa sổ và có dữ liệu trước đó."""
    hs = [h for h in history if h.get("q") is not None]
    win, steps = [], 0
    for h in reversed(hs):
        win.append(h)
        steps += max(h.get("steps_trained", 0), 0)
        if steps >= min_steps and len(win) >= 2:
            break
    if steps < min_steps or len(win) < 2:
        return False
    before = hs[:len(hs) - len(win)]
    if not before:
        return False
    return max(h["q"] for h in win) - max(h["q"] for h in before) < eps


def decide(gate_res, history, state, cfg, chain_round):
    """Trả về {'export': bool, 'reason': str, 'next': 'continue'|'stop', 'train_mode_next': 'normal'|'cooldown', 'why': [...]}"""
    tier, bal_ok = gate_res["tier"], gate_res["balance_ok"]
    pl = plateau(history, cfg.get("plateau_min_steps", 6000), cfg.get("plateau_eps", 0.5))
    cooled = bool(state.get("cooldown_used"))
    why = [f"mức chất lượng: {tier}", f"cân bằng kích thước/tốc độ: {'đạt' if bal_ok else 'chưa đạt'}",
           f"bão hoà: {'có' if pl else 'chưa'}", f"đã thử hạ learning rate: {'rồi' if cooled else 'chưa'}"]
    out = {"export": False, "reason": "", "next": "continue", "train_mode_next": "normal", "why": why, "plateau": pl}
    if tier == "excellent" and bal_ok:
        out.update(export=True, reason="chất lượng xuất sắc và cân bằng kích thước/tốc độ đạt", next="stop")
    elif tier == "good" and bal_ok and pl and cooled:
        out.update(export=True, reason="chất lượng tốt nhưng đã bão hoà (kể cả sau khi hạ learning rate) — xuất bản tốt nhất hiện có", next="stop")
    elif tier != "below" and not bal_ok and tier == "excellent":
        out.update(reason="chất lượng xuất sắc nhưng KHÔNG có cấu hình nào cân bằng được kích thước/tốc độ — không xuất", next="stop")
    elif pl and not cooled:
        out.update(reason="bão hoà: đợt sau hạ dần learning rate (cooldown) để vắt thêm chất lượng", train_mode_next="cooldown")
    elif pl and cooled:
        out.update(reason="đã bão hoà sau cooldown nhưng chưa đạt mức 'tốt' — dừng, cần thêm dữ liệu hoặc mô hình lớn hơn", next="stop")
    else:
        out.update(reason="chưa đủ tốt — tiếp tục huấn luyện")
    if out["next"] == "continue" and chain_round >= cfg.get("max_chain_rounds", 30):
        out.update(next="stop", reason=out["reason"] + " (đạt giới hạn số đợt nối liên tiếp)")
    return out


def adapt_knobs(lang_chrf, gap, max_focus=5):
    """Máy tự chỉnh cân bằng huấn luyện cho đợt sau từ kết quả đo: ngôn ngữ yếu hơn mặt bằng được lấy mẫu nhiều hơn;
    hướng en→X yếu hơn X→en nhiều thì tăng tỉ lệ mẫu en→X. Trả về (focus_langs, en_to_x_prob)."""
    vals = {l: v for l, v in lang_chrf.items() if v is not None}
    focus = []
    if len(vals) >= 6:
        mean = sum(vals.values()) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals.values()) / len(vals)) ** 0.5
        focus = sorted([l for l, v in vals.items() if v < mean - 0.5 * std], key=lambda l: vals[l])[:max_focus]
    p = 0.6
    if gap is not None:
        p = 0.66 if gap > 8 else (0.55 if gap < 3 else 0.6)
    return focus, p
