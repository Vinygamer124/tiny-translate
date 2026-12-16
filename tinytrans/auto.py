"""Pipeline TỰ ĐỘNG HOÀN TOÀN (workflow 10). Chỉ cần chọn tổng số phút của đợt; máy tự quyết mọi thứ còn lại.

Một đợt gồm 7 bước (thời gian mỗi bước KHÔNG cố định, xem planner.py):
  1 Gemini (luân phiên flash / flash-lite, hết quota thì nhường thời gian, sau giờ reset tự dùng lại)   2 Clean (chỉ khi có dữ liệu mới)
  3 Huấn luyện (chạy tới giờ phần đuôi bắt đầu; không có số step cố định)   4 Benchmark điện thoại yếu/trung bình/mạnh (bản đầy đủ, không ONNX)
  5 Tinh chỉnh cân bằng kích thước/hiệu suất/chất lượng   6 Test 200 văn bản × 15 ngôn ngữ hai chiều (văn bản do Gemini sinh)
  7 Báo cáo PDF so sánh các đợt trước.  Giữa 6 và 7: nếu chất lượng xuất sắc và cân bằng đạt thì THỰC SỰ xuất ONNX.
"""
import argparse
import copy
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone

import yaml

from . import autostate as AS
from . import decide as DC
from . import planner as PL
from . import relstore as RS
from .common import LANGS, load_config

STATE_DIR, OUT = "auto/state", "auto/out"
STATE_F, HIST_F, ESET_F = f"{STATE_DIR}/auto_state.json", f"{STATE_DIR}/auto_history.jsonl", f"{STATE_DIR}/eval200_set.json"
CKPT_FILES = ["ckpt/last.pt", "ckpt/train_log.jsonl", "ckpt/eval_history.jsonl"]


def read_jsonl(path, tail=None):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        for line in (lines[-tail:] if tail else lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


class Auto:
    def __init__(self, a):
        self.a = a
        self.cfg = load_config()
        self.ac = self.cfg["auto"]
        self.t_start = float(a.start_ts) if a.start_ts else time.time()
        self.budget = a.minutes
        self.margin = PL.margin_min(self.budget)
        self.deadline = self.t_start + (self.budget - self.margin) * 60
        self.chain = a.chain
        self.run_id = os.environ.get("GITHUB_RUN_ID", datetime.now().strftime("%m%d%H%M"))
        self.key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.actual, self.status, self.stack = {}, {}, []
        self.rec = {"run_id": self.run_id, "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "budget_min": self.budget,
                    "chain_round": self.chain, "notes": []}
        self.gem_rows = 0
        self.gem_per_model = {}
        self.gemini_blocked = False
        self.gem_burst_n = 0
        self.ckpt_pushed = False
        self.prep = None

    # ------------------------------------------------------------ tiện ích
    def log(self, msg):
        print(f"[+{(time.time() - self.t_start) / 60:6.1f}p | còn {(self.deadline - time.time()) / 60:6.1f}p] {msg}", flush=True)

    def tail_total(self):
        return sum(self.plan.tail.values())

    @contextmanager
    def stage(self, name):
        """Đo thời gian ĐỘC QUYỀN (bước lồng nhau không bị tính hai lần) và cô lập lỗi: một bước hỏng không làm sập cả đợt."""
        print(f"::group::▶ {name}", flush=True)
        now = time.time()
        if self.stack:
            p = self.stack[-1]
            self.actual[p[0]] = self.actual.get(p[0], 0.0) + (now - p[1]) / 60
        self.stack.append([name, now])
        try:
            yield
            self.status.setdefault(name, "ok")
        except Exception as e:
            traceback.print_exc()
            self.status[name] = f"lỗi: {repr(e)[:200]}"
            self.log(f"BƯỚC {name} LỖI: {e!r} — đi tiếp các bước sau")
        finally:
            now = time.time()
            n, t0 = self.stack.pop()
            self.actual[n] = self.actual.get(n, 0.0) + (now - t0) / 60
            if self.stack:
                self.stack[-1][1] = now
            print("::endgroup::", flush=True)

    def progress(self):
        step, vl = 0, None
        for r in read_jsonl("ckpt/train_log.jsonl", tail=6000):
            if "step" in r:
                step = max(step, r["step"])
            if "valid_loss" in r:
                vl = (r["valid_loss"], r.get("valid_ppl"))
        return step, vl

    # ------------------------------------------------------------ chuẩn bị
    def setup(self):
        for d in ("data/raw", "data/synth", "data/clean", "ckpt", STATE_DIR, OUT):
            os.makedirs(d, exist_ok=True)
        RS.pull("auto-state", STATE_DIR)
        self.state = AS.load_state(STATE_F)
        self.history = AS.load_history(HIST_F)
        AS.clear_expired(self.state)
        RS.pull("data-clean", "data/clean", required=True)
        RS.pull("data-synth", "data/synth")
        RS.pull("model-ckpt", "ckpt")
        self.round = self.state["rounds"] + 1
        self.rec["round"] = self.round
        self.train_mode = "cooldown" if self.state.get("phase") == "cooldown_next" else "normal"
        self.rec["train_mode"] = self.train_mode
        try:
            from . import report
            self.prep = report.prepare_async()   # font + Chromium cài ngầm, không tính vào các bước khác
        except Exception as e:
            self.log(f"[warn] không chuẩn bị được Chromium: {e!r}")
        self.step0, _ = self.progress()
        self.log(f"Đợt #{self.round} · ngân sách {self.budget}p (lề an toàn {self.margin:.1f}p) · đợt nối {self.chain} · chế độ {self.train_mode} · step hiện tại {self.step0}")

    def synth_total(self):
        n = 0
        for p in os.listdir("data/synth") if os.path.isdir("data/synth") else []:
            if ".jsonl" in p:
                op = gzip.open if p.endswith(".gz") else open
                try:
                    with op(f"data/synth/{p}", "rt", encoding="utf-8") as f:
                        n += sum(1 for _ in f)
                except Exception:
                    pass
        return n

    def cleaned_rows(self):
        try:
            return json.load(open("data/clean/stats.json"))["synthetic_rows"]
        except Exception:
            return 0

    def clean_needed(self):
        try:
            done = set(json.load(open("data/clean/stats.json")).get("fix_files", []))
        except Exception:
            done = set()
        if os.path.isdir("data/synth") and any(p.startswith("fix-") and p not in done for p in os.listdir("data/synth")):
            return True     # có bản sửa chưa đưa vào train: clean ngay, không chờ đủ min_rows_to_reclean
        return self.synth_total() - self.cleaned_rows() >= self.ac["gemini"]["min_rows_to_reclean"]

    def make_plan(self):
        models = self.ac["gemini"]["models"]
        self.gem_models = AS.gemini_available(self.state, models) if self.key else []
        self.gemini_ok = bool(self.gem_models)
        g = self.rec.setdefault("gemini", {"rows": 0, "per_model": {}})
        g["available_at_start"] = list(self.gem_models)
        if not self.key:
            g["skipped_reason"] = "chưa có secret GEMINI_API_KEY"
        elif not self.gemini_ok:
            rs = AS.earliest_reset(self.state, models)
            g["skipped_reason"] = "đang hết quota ngày"
            if rs:
                g["reset_gmt7"] = AS.fmt_gmt7(rs)
            self.gemini_blocked = True
        need_set = (not os.path.exists(ESET_F)) or self.state["eval_set"].get("source") != "gemini"
        self.need_eval_set = need_set
        export_likely = self.state.get("last_tier") in ("good", "excellent") or self.state.get("pending_export")
        self.plan = PL.make_plan(self.budget, (time.time() - self.t_start) / 60, self.state, self.gemini_ok, need_set and self.gemini_ok,
                                 self.clean_needed() or self.gemini_ok, bool(export_likely), self.ac["gemini"]["max_share"])
        self.rec["plan"] = self.plan.as_dict()
        self.log("Kế hoạch: " + json.dumps(self.plan.as_dict(), ensure_ascii=False))

    # ------------------------------------------------------------ Gemini
    def absorb_pool(self, pool):
        for m, s in pool.s.items():
            if s["exhausted"]:
                AS.mark_exhausted(self.state, m, tz_name=self.ac["gemini"]["reset_tz"])
        self.gem_models = [m for m in self.gem_models if not pool.s.get(m, {}).get("exhausted") and not pool.s.get(m, {}).get("dead")]
        if not self.gem_models:
            self.gemini_blocked = True
            rs = AS.earliest_reset(self.state, self.ac["gemini"]["models"])
            if rs:
                self.rec["gemini"]["reset_gmt7"] = AS.fmt_gmt7(rs)

    def stage_eval_set(self):
        if not (self.gemini_ok and self.need_eval_set):
            return
        with self.stage("eval_set"):
            from . import eval200
            ver = self.state["eval_set"].get("version", 0) + 1
            eset, pool = eval200.generate_eval_set(self.gem_models, self.key, self.cfg["generate"], self.ac["eval"]["n_texts"], ver, self.log)
            self.absorb_pool(pool)
            if eset:
                json.dump(eset, open(ESET_F, "w", encoding="utf-8"), ensure_ascii=False)
                self.state["eval_set"] = {"version": ver, "source": "gemini"}
                RS.push("auto-state", [ESET_F])
                self.log(f"Bộ test Gemini v{ver}: {len(eset['texts'])} văn bản, {eset['n_refs']} bản dịch tham chiếu")
            else:
                self.status["eval_set"] = "không sinh đủ văn bản (hết quota?) — dùng bộ cũ/OPUS"

    def run_gemini(self, until_ts, label):
        import random
        from .generate_gemini import GeminiPool, load_done, load_seeds
        g = self.cfg["generate"]
        want = list(LANGS[1:])
        RS.pull("data-raw", "data/raw", patterns=["en-vi.train.jsonl.gz", "en-es.train.jsonl.gz", "en-fr.train.jsonl.gz"])
        random.seed(time.time())
        seeds = load_seeds("data/raw", "seeds/custom.txt", load_done("data/synth", want))
        gr = self.rec["gemini"]
        if not seeds:
            gr["stop"] = "hết câu seed"
            return None
        pool = GeminiPool(self.gem_models, self.key, g, want)
        out = f"data/synth/auto-{self.run_id}-{label}.jsonl"
        res = pool.run(seeds, out, until_ts, 100000, g["rows_per_request"], g["rpm"])
        gzp = out + ".gz"
        with open(out, "rb") as fi, gzip.open(gzp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(out)
        if res["rows"] > 0:
            RS.push("data-synth", [gzp])
        self.gem_rows += res["rows"]
        gr["rows"] = self.gem_rows
        gr["stop"] = res["stop"]
        pm = gr.setdefault("per_model", {})
        for m, s in res["per_model"].items():
            q = pm.setdefault(m, {"ok": 0, "rows": 0, "exhausted": False, "dead": False})
            q["ok"] += s["ok"]; q["rows"] += s["rows"]; q["exhausted"] |= s["exhausted"]; q["dead"] |= s["dead"]
        self.absorb_pool(pool)
        avg = self.state["gemini"].get("avg_stage_min")
        self.state["gemini"]["avg_stage_min"] = round(res["minutes"] if avg is None else 0.5 * res["minutes"] + 0.5 * avg, 1)
        self.log(f"Gemini xong: +{res['rows']} dòng, dừng vì '{res['stop']}'")
        return res

    def stage_gemini(self):
        if not self.gemini_ok or self.plan.gemini_cap <= 0:
            return
        until = min(time.time() + self.plan.gemini_cap * 60, self.deadline - (self.tail_total() + PL.MIN_TRAIN_MIN) * 60)
        if until - time.time() < 5 * 60:
            self.rec["gemini"]["skipped_reason"] = "không đủ thời gian"
            return
        with self.stage("gemini"):
            self.run_gemini(until, "a")

    # ------------------------------------------------------------ Chấm lại hàng đợi của workflow 07
    def stage_review(self):
        rc = self.cfg["review"]
        rv = self.rec.setdefault("review", {})
        if not (self.gemini_ok and os.path.exists("ckpt/last.pt") and RS.exists("review-queue")):
            rv["skipped"] = "thiếu Gemini / checkpoint / release review-queue"
            return
        with self.stage("review"):
            from types import SimpleNamespace
            from . import review as RV
            from .translate_file import run_checkpoint
            RS.pull("review-queue", "data/queue", required=True)
            queue = RV.load_queue("data/queue")
            state_f = f"{STATE_DIR}/review_state.json"
            state = json.load(open(state_f, encoding="utf-8")) if os.path.exists(state_f) else {}
            items = RV.select_queue(queue, state, rc["auto_max_items"])
            if not items:
                rv["skipped"] = "hàng đợi trống"
                return
            run_checkpoint(items, SimpleNamespace(ckpt="ckpt/last.pt", data="data/clean"))
            exhausted = []
            RV.review(items, models=self.gem_models, exhausted=exhausted)
            for m in exhausted:
                AS.mark_exhausted(self.state, m, tz_name=self.ac["gemini"]["reset_tz"])
            self.gem_models = [m for m in self.gem_models if m not in exhausted]
            if not self.gem_models:
                self.gemini_ok, self.gemini_blocked = False, True
            RV.update_queue_state(items, state, self.round, rc["max_fix_rounds"], rc["fix_max_score"])
            rows = RV.training_rows(items)
            if rows:
                out = f"data/synth/fix-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{self.run_id}.jsonl.gz"
                with gzip.open(out, "wt", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                if not RS.push("data-synth", [out]):
                    raise RuntimeError("đẩy bản sửa lên data-synth thất bại")
            json.dump(state, open(state_f, "w", encoding="utf-8"), ensure_ascii=False)
            scores = [x["score"] for x in items if "score" in x]
            rv.update(queue=len(queue), checked=len(scores), avg_score=round(sum(scores) / len(scores), 2) if scores else None,
                      passed_total=sum(1 for x in queue if (state.get(RV.item_key(x)) or {}).get("passed")), new_rows=len(rows))
            self.log(f"Chấm lại: {rv}")

    # ------------------------------------------------------------ Clean
    def run_clean(self, until_ts):
        RS.pull("data-raw", "data/raw")
        tmp = "data/clean_new"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in ("spm.model", "spm.vocab"):
            shutil.copy(f"data/clean/{f}", tmp)
        r = subprocess.run([sys.executable, "-m", "tinytrans.clean", "--raw", "data/raw", "--synth", "data/synth", "--out", tmp, "--reuse-spm"],
                           timeout=max(120, until_ts - time.time()))
        if r.returncode != 0:
            raise RuntimeError(f"clean thoát mã {r.returncode}")
        files = ["train.npz", "valid.npz", "test.jsonl", "spm.model", "spm.vocab", "stats.json"]
        for f in files:
            shutil.move(f"{tmp}/{f}", f"data/clean/{f}")
        RS.push("data-clean", [f"data/clean/{f}" for f in files])
        try:
            st = json.load(open("data/clean/stats.json"))
            self.rec["clean"] = {"ran": True, "train_pairs": st.get("train"), "synthetic_rows": st.get("synthetic_rows")}
        except Exception:
            self.rec["clean"] = {"ran": True}

    def stage_clean(self):
        if not self.clean_needed():
            self.rec["clean"] = {"ran": False, "reason": "không có dữ liệu Gemini mới đủ lớn"}
            return
        with self.stage("clean"):
            self.run_clean(self.deadline - (self.tail_total() + PL.MIN_TRAIN_MIN) * 60 + 5 * 60)

    # ------------------------------------------------------------ Huấn luyện
    def write_train_config(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["train"]["total_steps"] = 10 ** 9      # KHÔNG có số step cố định: máy quyết định dừng ở cấp pipeline
        if self.state.get("focus_langs") is not None:
            cfg["train"]["focus_langs"] = self.state["focus_langs"]
        if self.state.get("en_to_x_prob"):
            cfg["train"]["en_to_x_prob"] = self.state["en_to_x_prob"]
        path = "auto/train_config.yml"
        yaml.safe_dump(cfg, open(path, "w", encoding="utf-8"), allow_unicode=True)
        self.rec["focus_used"] = cfg["train"].get("focus_langs")
        return path

    def push_ckpt(self):
        if os.path.exists("ckpt/last.pt"):
            ok = RS.push("model-ckpt", CKPT_FILES)
            self.ckpt_pushed = ok
            self.log("Đã đẩy checkpoint lên release model-ckpt" if ok else "[warn] đẩy checkpoint THẤT BẠI")

    def maybe_resume_gemini(self, remaining_min):
        """Sau giờ reset quota (15h GMT+7) mà trước đó Gemini bị chặn: chen một lượt Gemini ngắn rồi (nếu đủ dữ liệu mới) clean lại."""
        gc = self.ac["gemini"]
        if not (self.key and self.gemini_blocked) or remaining_min < gc["resume_min_remaining_min"]:
            return
        AS.clear_expired(self.state)
        avail = AS.gemini_available(self.state, gc["models"])
        if not avail:
            return
        self.gem_models, self.gemini_ok, self.gemini_blocked = avail, True, False
        self.gem_burst_n += 1
        burst = min(gc["burst_min"], 0.25 * remaining_min)
        self.log(f"Quota Gemini đã reset — quay lại Gemini {burst:.0f} phút giữa đợt")
        until = time.time() + burst * 60
        with self.stage("gemini"):
            self.run_gemini(until, f"b{self.gem_burst_n}")
        if self.clean_needed():
            with self.stage("clean"):
                self.run_clean(time.time() + min(remaining_min - burst - 5, PL.est_cost("clean", self.state, 1.0) * 2) * 60)

    def stage_train(self):
        if not os.path.exists("data/clean/train.npz"):
            raise RuntimeError("thiếu data/clean/train.npz")
        cfgp = self.write_train_config()
        tc = self.ac["train"]
        t_stop = self.deadline - (self.tail_total() + 3) * 60          # +3 phút để đẩy checkpoint
        first = True
        with self.stage("train"):
            while True:
                remaining = (t_stop - time.time()) / 60
                if remaining < tc["min_slice_min"]:
                    break
                if first is False and self.train_mode != "cooldown":
                    self.maybe_resume_gemini(remaining)
                    remaining = (t_stop - time.time()) / 60
                    if remaining < tc["min_slice_min"]:
                        break
                slice_min, last = remaining - 1.5, True
                if self.train_mode == "normal" and slice_min > tc["slice_min"] * 1.5:
                    slice_min, last = tc["slice_min"], False
                cmd = [sys.executable, "-m", "tinytrans.train", "--data", "data/clean", "--ckpt", "ckpt", "--config", cfgp,
                       "--max-minutes", f"{slice_min:.1f}", "--total-steps", str(10 ** 9)]
                if not first:
                    cmd.append("--skip-checks")
                if not last:
                    cmd.append("--no-final-eval")
                if self.train_mode == "cooldown":
                    cmd += ["--lr-decay-minutes", f"{slice_min:.1f}"]
                self.log(f"Huấn luyện lát {slice_min:.0f}p ({'cuối' if last else 'giữa'}, {self.train_mode})")
                r = subprocess.run(cmd)
                first = False
                if r.returncode != 0:
                    raise RuntimeError(f"train thoát mã {r.returncode}")
                if last:
                    break
        self.push_ckpt()
        step1, vl = self.progress()
        self.rec.update({"steps_start": self.step0, "steps_end": step1, "steps_trained": max(step1 - self.step0, 0)})
        if vl:
            self.rec["valid_loss"], self.rec["valid_ppl"] = vl
        mins = self.actual.get("train", 0) or 1e-9
        self.rec["steps_per_hour"] = round(self.rec["steps_trained"] / (mins / 60), 1)

    # ------------------------------------------------------------ phần đuôi
    def later_reserve(self, after):
        order = ["phone_bench", "tune", "eval200", "export", "report"]
        return sum(self.plan.tail.get(s, 0.0) for s in order[order.index(after) + 1:])

    def tail_deadline(self, name):
        return PL.stage_deadline(time.time(), self.deadline, self.plan.tail[name], self.later_reserve(name))

    def stage_phone(self):
        with self.stage("phone_bench"):
            if not os.path.exists("ckpt/last.pt"):
                raise RuntimeError("chưa có checkpoint")
            from . import phone_bench
            self.rec["phone"] = phone_bench.run_bench("ckpt/last.pt", "data/clean", f"{OUT}/phone", self.cfg, self.plan.scale, self.tail_deadline("phone_bench"))

    def stage_tune(self):
        with self.stage("tune"):
            from . import tune
            self.rec["tune"] = tune.run_tune("ckpt/last.pt", "data/clean", self.rec.get("phone"), self.cfg, self.state, self.plan.scale,
                                             self.tail_deadline("tune"))
            self.log(f"Chọn phương án: {self.rec['tune']['selected']}")

    def stage_eval200(self):
        with self.stage("eval200"):
            import sentencepiece as spm
            import torch
            from . import eval200
            from .common import tag_ids
            from .evaluate import load_tests
            from .model import load_ema
            torch.set_num_threads(os.cpu_count() or 2)
            model, ck = load_ema("ckpt/last.pt")
            model.eval()
            sp = spm.SentencePieceProcessor(model_file="data/clean/spm.model")
            tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
            if not os.path.exists(ESET_F):
                json.dump(eval200.fallback_eval_set("data/clean/test.jsonl", self.ac["eval"]["n_texts"], self.state["eval_set"].get("version", 0) + 1),
                          open(ESET_F, "w", encoding="utf-8"), ensure_ascii=False)
                self.state["eval_set"] = {"version": self.state["eval_set"].get("version", 0) + 1, "source": "opus-fallback"}
                self.rec["notes"].append("Không có bộ test Gemini: đã dùng câu OPUS giữ riêng (tham chiếu chỉ có từng phần).")
            eset = json.load(open(ESET_F, encoding="utf-8"))
            dl = self.tail_deadline("eval200")
            opus_dl = time.time() + 0.35 * (dl - time.time())
            sm, _ = eval200.run_opus_eval(model, sp, tags, ml, load_tests("data/clean/test.jsonl"), self.ac["eval"]["opus_n_per_dir"], opus_dl)
            self.rec["opus"] = sm
            self.rec["eval200"] = eval200.run_eval200(model, sp, tags, ml, eset, dl, self.log)
            self.rec["eval_set_version"] = eset.get("version")

    # ------------------------------------------------------------ quyết định + xuất ONNX
    def metrics(self):
        o, e = self.rec.get("opus") or {}, self.rec.get("eval200") or {}
        loops = [x for x in (o.get("loop_rate"), e.get("loop_rate")) if x is not None]
        scr = [x for x in (o.get("script_ok"), e.get("script_ok")) if x is not None]
        return {"opus_chrf": o.get("avg_chrf"), "ref_chrf": e.get("ref_chrf"), "roundtrip_chrf": e.get("roundtrip_chrf"),
                "worst_ratio": e.get("worst_ratio"), "loop_rate": round(sum(loops) / len(loops), 4) if loops else None,
                "script_ok": round(sum(scr) / len(scr), 4) if scr else None}

    def stage_decide(self):
        with self.stage("decide"):
            m = self.metrics()
            self.rec["metrics"] = m
            self.rec["q"] = DC.composite_q(m)
            gate = DC.evaluate_gate(m, self.ac["gate"], (self.rec.get("tune") or {}).get("bal"))
            complete = bool((self.rec.get("eval200") or {}).get("complete")) and (self.rec.get("opus") or {}).get("n_dirs", 0) >= 30
            if gate["tier"] == "excellent" and not complete:
                gate["tier"] = "good"
                self.rec["notes"].append("Bộ test chưa đo đủ (hết thời gian hoặc thiếu tham chiếu) nên chưa thể xếp mức 'xuất sắc'.")
            self.rec["gate"] = gate
            cur = {"q": self.rec["q"], "steps_trained": self.rec.get("steps_trained", 0)}
            dec = DC.decide(gate, self.history + [cur], self.state, self.ac["decide"], self.chain)
            if self.rec.get("steps_trained", 0) <= 0 and dec["next"] == "continue":
                dec.update(next="stop", reason=dec["reason"] + " — nhưng đợt này không train thêm được step nào nên dừng chuỗi để tránh lặp vô ích")
            self.rec["decision"] = dec
            self.log(f"Q={self.rec['q']} · mức {gate['tier']} · cân bằng {'đạt' if gate['balance_ok'] else 'chưa đạt'} · {dec['reason']}")
            # máy tự chỉnh cân bằng huấn luyện cho đợt sau
            ev = (self.rec.get("eval200") or {}).get("per_lang") or {}
            vals = {l: v.get("en2x_ref") for l, v in ev.items() if v.get("en2x_ref") is not None}
            if len(vals) < 8:
                vals = {l: v.get("en2x") for l, v in ((self.rec.get("opus") or {}).get("per_lang") or {}).items()}
            focus, p = DC.adapt_knobs(vals, (self.rec.get("opus") or {}).get("gap_x2en_minus_en2x"))
            self.state["focus_langs"], self.state["en_to_x_prob"] = focus, p
            self.rec["focus_langs"] = focus

    def stage_export(self):
        dec = self.rec.get("decision") or {}
        ex = self.rec.setdefault("export", {"done": False})
        if not dec.get("export"):
            return
        need = PL.est_cost("export", self.state, self.plan.scale)
        if (self.deadline - time.time()) / 60 < need + self.plan.tail.get("report", 5.0):
            dec.update(export=False, next="continue", reason=dec["reason"] + " — chưa đủ thời gian xuất ONNX trong đợt này, sẽ xuất ở đợt kế tiếp")
            self.state["pending_export"] = True
            return
        with self.stage("export"):
            version = datetime.now(timezone.utc).strftime("%Y.%m.%d-%H%M")
            variants = ",".join(self.rec["tune"]["export_variants"])
            od = f"{OUT}/onnx"
            os.makedirs(od, exist_ok=True)
            r = subprocess.run([sys.executable, "-m", "tinytrans.export_onnx", "--ckpt", "ckpt/last.pt", "--data", "data/clean", "--out", od,
                                "--version", version, "--variants", variants], timeout=max(300, self.deadline - time.time() - 4 * 60))
            rep = {}
            try:
                rep = json.load(open(f"{od}/export_report.json", encoding="utf-8"))
            except Exception:
                pass
            if r.returncode != 0:
                ex["error"] = "xuất/kiểm tra ONNX không đạt (xem log bước export) — không phát hành"
                dec.update(next="stop", export=False, reason=dec["reason"] + " — nhưng bước xuất ONNX thất bại kiểm tra thật")
                raise RuntimeError(ex["error"])
            rec_variant = rep.get("recommended", "fp32")
            notes = f"{od}/RELEASE.md"
            extra = (f"\n\n## Quyết định tự động (đợt #{self.round})\n- {dec['reason']}\n- Q = {self.rec.get('q')} · mức {self.rec['gate']['tier']} · step {self.rec.get('steps_end')}\n"
                     f"- Phương án cân bằng được chọn ở bước 5: `{self.rec['tune']['selected']}` (gói ~{self.rec['tune']['bal']['size_mb']} MB, mất {self.rec['tune']['bal']['drop']} chrF)\n"
                     f"- Báo cáo PDF đầy đủ: release `auto-state` → report-latest.pdf\n")
            open(notes, "a", encoding="utf-8").write(extra)
            tag = f"model-v{version}"
            files = sorted(f"{od}/{f}" for f in os.listdir(od) if f.startswith("tiny-translate-") and f.endswith(".zip")) + [f"{od}/export_report.json"]
            rr = RS.create_release(tag, f"Tiny-Translate {version}", notes, files)
            if rr.returncode != 0:
                raise RuntimeError(f"tạo release lỗi: {(rr.stderr or '')[-200:]}")
            ex.update(done=True, tag=tag, recommended=rec_variant, variants=list(rep.get("variants", {})))
            # cập nhật tỉ lệ tốc độ THẬT từ số đo khi xuất để các lần tinh chỉnh sau chính xác hơn
            try:
                vs = rep["variants"]
                base = vs["fp32"][vs["fp32"].get("used_kind", "kv")]["ms_per_sentence"]
                for v, i in vs.items():
                    k = i.get("used_kind")
                    if k and "error" not in i[k] and base:
                        self.state["speed_ratio"][v] = round(i[k]["ms_per_sentence"] / base, 3)
            except Exception:
                pass
            self.state["last_export"] = {"tag": tag, "round": self.round, "q": self.rec.get("q")}
            self.state["pending_export"] = False
            self.log(f"ĐÃ XUẤT ONNX: {tag} (khuyến nghị {rec_variant})")

    # ------------------------------------------------------------ báo cáo + kết thúc
    def stage_report(self):
        with self.stage("report"):
            from . import report
            self.rec["actual_min"] = {k: round(v, 1) for k, v in self.actual.items()}
            self.rec["stage_status"] = dict(self.status)
            tl = read_jsonl("ckpt/train_log.jsonl", tail=20000)
            eh = read_jsonl("ckpt/eval_history.jsonl")
            name = f"report-{self.round:03d}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}"
            path, how = report.make_pdf(self.rec, self.history, tl, eh, f"{OUT}/report", self.prep, name)
            self.report_path = path
            self.log(f"Báo cáo PDF ({how}): {path}")

    def finalize(self):
        rec, st = self.rec, self.state
        rec["actual_min"] = {k: round(v, 1) for k, v in self.actual.items()}
        rec["stage_status"] = dict(self.status)
        rec["gemini"]["rows"] = self.gem_rows
        dec = rec.get("decision") or {"next": "stop", "reason": "không ra được quyết định (có bước lỗi)", "train_mode_next": "normal", "plateau": False}
        rec["decision"] = dec
        for s, v in self.actual.items():
            if s in ("gemini", "clean", "phone_bench", "tune", "eval200", "export", "report", "eval_set") and self.status.get(s, "ok") == "ok":
                AS.ema_duration(st, s, v * (1.5 if s == "eval200" and not (rec.get("eval200") or {}).get("complete", True) else 1.0))
        st["rounds"] = self.round
        if self.train_mode == "cooldown":
            st["cooldown_used"] = True
            st["phase"] = "normal"
        elif not dec.get("plateau") and rec.get("q") is not None:
            st["cooldown_used"] = False
        if dec.get("train_mode_next") == "cooldown":
            st["phase"] = "cooldown_next"
        st["last_tier"] = (rec.get("gate") or {}).get("tier")
        if rec.get("q") is not None and (st.get("best_q") is None or rec["q"] > st["best_q"]):
            st["best_q"], st["best_round"] = rec["q"], self.round
        stop_ok = dec["next"] == "stop"
        will_continue = self.a.auto_next and not stop_ok
        rec["will_continue"] = will_continue
        AS.append_history(HIST_F, rec)
        AS.save_state(st, STATE_F)
        files = [STATE_F, HIST_F] + [f for f in (ESET_F, f"{STATE_DIR}/review_state.json") if os.path.exists(f)]
        rp = getattr(self, "report_path", None)
        if rp and os.path.exists(rp):
            latest = f"{OUT}/report-latest.pdf"
            shutil.copy(rp, latest)
            files += [rp, latest]
        RS.push("auto-state", files)
        RS.prune("auto-state", "report-0", 15)
        if os.environ.get("GITHUB_OUTPUT"):
            open(os.environ["GITHUB_OUTPUT"], "a").write(f"next={'continue' if will_continue else 'stop'}\n")
        self.write_summary(will_continue)

    def write_summary(self, will_continue):
        r, d, ex = self.rec, self.rec["decision"], self.rec.get("export") or {}
        m = r.get("metrics") or {}
        L = [f"## 10 Auto — đợt #{r['round']} ({self.budget} phút)",
             f"**{'ĐÃ XUẤT ONNX: ' + str(ex.get('tag')) if ex.get('done') else 'Chưa xuất ONNX'}** — {d['reason']}",
             f"- Step: {r.get('steps_start')} → {r.get('steps_end')} · Q = {r.get('q')} · mức {(r.get('gate') or {}).get('tier')}",
             f"- chrF OPUS {m.get('opus_chrf')} · tham chiếu Gemini {m.get('ref_chrf')} · khứ hồi {m.get('roundtrip_chrf')}",
             f"- Gemini +{r['gemini'].get('rows', 0)} dòng ({r['gemini'].get('stop', r['gemini'].get('skipped_reason', '-'))})" +
             (f" · dùng lại được từ {r['gemini']['reset_gmt7']}" if r["gemini"].get("reset_gmt7") else ""),
             "- Chấm lại câu workflow 07: " + (f"{r['review']['checked']} câu · điểm TB {r['review']['avg_score']}/5 · đạt {r['review']['passed_total']}/{r['review']['queue']} · +{r['review']['new_rows']} dòng sửa"
                                                if (r.get("review") or {}).get("checked") is not None else str((r.get("review") or {}).get("skipped", "-"))),
             "- Thời gian thực tế (phút): " + ", ".join(f"{k} {v}" for k, v in r["actual_min"].items()),
             "- Trạng thái: " + ", ".join(f"{k}={v}" for k, v in r["stage_status"].items() if v != "ok") if any(v != "ok" for v in r["stage_status"].values()) else "- Mọi bước chạy ổn",
             f"- Đợt kế: **{'tự nối' if will_continue else 'dừng'}**"]
        p = os.environ.get("GITHUB_STEP_SUMMARY")
        if p:
            open(p, "a", encoding="utf-8").write("\n".join(L) + "\n")
        print("\n".join(L))

    def run(self):
        try:
            self.setup()
            self.make_plan()
            self.stage_eval_set()
            self.stage_review()      # trước Gemini sinh dữ liệu, vì bước đó có thể dùng hết quota ngày
            self.stage_gemini()
            self.stage_clean()
            try:
                self.stage_train()
            finally:
                if not self.ckpt_pushed:
                    self.push_ckpt()
            self.stage_phone()
            self.stage_tune()
            self.stage_eval200()
            self.stage_decide()
            self.stage_export()
            self.stage_report()
        finally:
            try:
                self.finalize()
            except Exception:
                traceback.print_exc()
                if os.environ.get("GITHUB_OUTPUT"):
                    open(os.environ["GITHUB_OUTPUT"], "a").write("next=stop\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, required=True, choices=PL.CHOICES)
    ap.add_argument("--start-ts", default="")
    ap.add_argument("--chain", type=int, default=1)
    ap.add_argument("--auto-next", type=lambda s: s.lower() == "true", default=True)
    Auto(ap.parse_args()).run()


if __name__ == "__main__":
    main()
