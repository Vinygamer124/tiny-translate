"""Kiểm thử phần logic thuần Python của pipeline tự động (không cần torch / mạng).  Chạy: python -m pytest tests -q   hoặc   python tests/test_auto_logic.py"""
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinytrans import autostate as AS, decide as DC, planner as PL  # noqa: E402

GATE = {"good": {"opus_chrf": 42, "ref_chrf": 48, "roundtrip_chrf": 50, "worst_ratio": .55, "loop_rate": .05, "script_ok": .95},
        "excellent": {"opus_chrf": 50, "ref_chrf": 58, "roundtrip_chrf": 60, "worst_ratio": .7, "loop_rate": .02, "script_ok": .98},
        "balance": {"size_budget_mb": 45, "max_drop": 1.0, "budget_ms_weak": 2500, "budget_ms_mid": 1500}}
GOOD_M = {"opus_chrf": 51, "ref_chrf": 60, "roundtrip_chrf": 62, "worst_ratio": .8, "loop_rate": .01, "script_ok": .99}
BAL = {"size_mb": 32, "drop": .4, "est_ms_weak": 900, "est_ms_mid": 400}
CFG = {"plateau_min_steps": 6000, "plateau_eps": .5, "max_chain_rounds": 30}


def test_planner_always_leaves_train_time():
    for b in PL.CHOICES:
        for gem in (True, False):
            p = PL.make_plan(b, 4.0, {}, gem, True, True, True)
            assert p.train_expected >= PL.MIN_TRAIN_MIN, (b, gem, p)
            assert p.usable <= b - PL.margin_min(b)


def test_gemini_reset_is_15h_gmt7_in_winter():
    r = AS.next_quota_reset(datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc))
    assert AS.fmt_gmt7(r).startswith("15:00 15/12")


def test_exhausted_then_available_after_reset():
    st = AS.default_state()
    now = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)
    AS.mark_exhausted(st, "a", now)
    assert AS.gemini_available(st, ["a", "b"], now) == ["b"]
    assert AS.gemini_available(st, ["a"], datetime(2026, 12, 16, 8, 1, tzinfo=timezone.utc)) == ["a"]


def test_excellent_exports_only_if_balance_ok():
    g = DC.evaluate_gate(GOOD_M, GATE, BAL)
    assert g["tier"] == "excellent" and DC.decide(g, [], AS.default_state(), CFG, 1)["export"]
    g2 = DC.evaluate_gate(GOOD_M, GATE, dict(BAL, size_mb=99))
    assert not DC.decide(g2, [], AS.default_state(), CFG, 1)["export"]


def test_unmeasured_never_counts_as_good():
    assert DC.evaluate_gate({k: None for k in GOOD_M}, GATE, BAL)["tier"] == "below"


def test_plateau_cooldown_then_export_good():
    hist = [{"q": 30, "steps_trained": 5000}, {"q": 36, "steps_trained": 5000}, {"q": 36.2, "steps_trained": 4000}, {"q": 36.3, "steps_trained": 4000}]
    g = DC.evaluate_gate(dict(GOOD_M, opus_chrf=44), GATE, BAL)
    d = DC.decide(g, hist, AS.default_state(), CFG, 3)
    assert d["train_mode_next"] == "cooldown" and d["next"] == "continue" and not d["export"]
    st = AS.default_state(); st["cooldown_used"] = True
    assert DC.decide(g, hist, st, CFG, 4)["export"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
