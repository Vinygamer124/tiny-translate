"""Trạng thái bền vững của pipeline tự động (lưu ở release `auto-state`): quota Gemini, thời lượng đo được, lịch sử các đợt.
THUẦN PYTHON (không cần torch)."""
import json
import os
from datetime import datetime, timedelta, timezone

GMT7 = timezone(timedelta(hours=7))


def now_utc():
    return datetime.now(timezone.utc)


def default_state():
    return {"version": 1, "rounds": 0,
            "gemini": {"models": {}, "avg_stage_min": None},
            "durations_min": {}, "speed_ratio": {}, "focus_langs": None,
            "phase": "normal", "cooldown_used": False,
            "eval_set": {"version": 0, "source": None},
            "best_q": None, "best_round": None, "last_export": None}


def load_state(path):
    st = default_state()
    if os.path.exists(path):
        try:
            loaded = json.load(open(path, encoding="utf-8"))
            for k, v in loaded.items():
                st[k] = v
        except Exception as e:
            print("[warn] state hỏng, dùng mặc định:", repr(e))
    return st


def save_state(st, path):
    tmp = path + ".tmp"
    json.dump(st, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def load_history(path):
    rows = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def append_history(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ema_duration(st, stage, minutes, alpha=0.5):
    old = st["durations_min"].get(stage)
    st["durations_min"][stage] = round(minutes if old is None else alpha * minutes + (1 - alpha) * old, 2)


# ---------------------------------------------------------------- quota Gemini
def next_quota_reset(now=None, tz_name="America/Los_Angeles"):
    """Quota ngày của Gemini reset lúc 0h giờ Thái Bình Dương (= 15h GMT+7 mùa đông, 14h GMT+7 mùa hè)."""
    now = now or now_utc()
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz_name)
        local = now.astimezone(tz)
        nxt = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return nxt.astimezone(timezone.utc)
    except Exception:  # không có tzdata: dùng đúng mốc 15h GMT+7 như bạn mô tả
        loc = now.astimezone(GMT7)
        nxt = loc.replace(hour=15, minute=0, second=0, microsecond=0)
        if nxt <= loc:
            nxt += timedelta(days=1)
        return nxt.astimezone(timezone.utc)


def fmt_gmt7(dt):
    return dt.astimezone(GMT7).strftime("%H:%M %d/%m GMT+7")


def _parse(ts):
    return datetime.fromisoformat(ts) if ts else None


def gemini_available(st, models, now=None):
    """Các model còn dùng được ngay (chưa bị đánh dấu hết quota hoặc đã qua giờ reset)."""
    now = now or now_utc()
    out = []
    for m in models:
        until = _parse(st["gemini"]["models"].get(m, {}).get("exhausted_until"))
        if until is None or now >= until:
            out.append(m)
    return out


def mark_exhausted(st, model, now=None, tz_name="America/Los_Angeles"):
    now = now or now_utc()
    rec = st["gemini"]["models"].setdefault(model, {})
    rec["exhausted_until"] = next_quota_reset(now, tz_name).isoformat()
    rec["exhausted_at"] = now.isoformat()


def clear_expired(st, now=None):
    now = now or now_utc()
    for rec in st["gemini"]["models"].values():
        until = _parse(rec.get("exhausted_until"))
        if until and now >= until:
            rec["exhausted_until"] = None


def earliest_reset(st, models, now=None):
    """Giờ sớm nhất một model được dùng lại (None nếu đang có model dùng được)."""
    now = now or now_utc()
    if gemini_available(st, models, now):
        return None
    return min(_parse(st["gemini"]["models"][m]["exhausted_until"]) for m in models)
