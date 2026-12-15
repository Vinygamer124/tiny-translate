"""Chia thời gian cho một đợt tự động. THUẦN PYTHON (không cần torch) nên kiểm thử được.

Nguyên tắc (không có phần trăm cố định cho từng bước):
  1. Dành riêng phần ĐUÔI (benchmark, tinh chỉnh, test 200 văn bản, xuất ONNX nếu có thể, báo cáo) theo chi phí ĐO ĐƯỢC ở các đợt trước
     (chưa có số đo thì dùng giá trị mặc định, co lại theo ngân sách).
  2. Gemini chỉ có một "trần" thời gian; hết quota là dừng ngay, thời gian chưa dùng tự chảy sang bước huấn luyện.
  3. Huấn luyện KHÔNG có độ dài cố định: chạy cho tới khi tới giờ phần đuôi bắt đầu.
"""
from dataclasses import dataclass, field

STAGES = ["gemini", "clean", "train", "phone_bench", "tune", "eval200", "export", "report"]
CHOICES = (90, 120, 320, 360)

# phút ở khối lượng đầy đủ trên runner 4 nhân (chỉ dùng khi chưa có số đo thật)
DEFAULT_COST = {"eval_set": 4.0, "clean": 10.0, "phone_bench": 7.0, "tune": 10.0, "eval200": 14.0, "export": 14.0, "report": 5.0}
MIN_TRAIN_MIN = 15.0
SAFETY = 1.25   # hệ số an toàn nhân vào chi phí đo được


def margin_min(budget):
    """Lề an toàn cuối đợt: để đẩy checkpoint/trạng thái/báo cáo lên Releases trước giờ GitHub cắt job."""
    return max(6.0, 0.04 * budget)


def work_scale(budget):
    """Đợt ngắn thì giảm KHỐI LƯỢNG (số câu benchmark/tinh chỉnh), đợt dài làm đủ."""
    return round(min(1.0, max(0.45, 0.45 + 0.55 * (budget - 90) / (320 - 90))), 3)


def est_cost(stage, state, scale):
    d = (state or {}).get("durations_min", {}).get(stage)
    if d:
        return round(max(d * SAFETY, 1.0), 1)
    return round(DEFAULT_COST[stage] * (scale if stage in ("phone_bench", "tune") else 1.0), 1)


@dataclass
class Plan:
    budget: float
    margin: float
    scale: float
    usable: float                      # phút còn dùng được tính từ lúc lập kế hoạch tới giờ chốt
    tail: dict = field(default_factory=dict)
    tail_total: float = 0.0
    gemini_cap: float = 0.0
    eval_set_est: float = 0.0
    clean_est: float = 0.0
    train_expected: float = 0.0
    notes: list = field(default_factory=list)

    def as_dict(self):
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def make_plan(budget, elapsed_min, state, gemini_ok, need_eval_set, clean_likely, export_likely, gemini_max_share=0.30):
    sc = work_scale(budget)
    mg = margin_min(budget)
    usable = max(budget - mg - elapsed_min, 0.0)
    p = Plan(budget=budget, margin=mg, scale=sc, usable=usable)
    p.tail = {s: est_cost(s, state, sc) for s in ("phone_bench", "tune", "eval200", "report")}
    if export_likely:
        p.tail["export"] = est_cost("export", state, sc)
    p.eval_set_est = est_cost("eval_set", state, sc) if (need_eval_set and gemini_ok) else 0.0
    p.clean_est = est_cost("clean", state, sc) if clean_likely else 0.0
    p.tail_total = round(sum(p.tail.values()), 1)

    free = usable - p.tail_total - p.eval_set_est
    if gemini_ok:
        cap = max(gemini_max_share * free, 0.0)
        avg = ((state or {}).get("gemini") or {}).get("avg_stage_min")
        if avg:
            cap = min(cap, max(8.0, 1.3 * avg))     # lần trước hết quota nhanh thì đừng xin nhiều
        p.gemini_cap = round(cap, 1) if cap >= 6 else 0.0
    p.train_expected = round(free - p.gemini_cap - p.clean_est, 1)

    # không đủ thời gian cho huấn luyện tối thiểu: cắt dần các phần phụ
    if p.train_expected < MIN_TRAIN_MIN and p.gemini_cap:
        p.notes.append("ngân sách chật: bỏ Gemini để dành thời gian huấn luyện")
        p.gemini_cap = 0.0
        p.train_expected = round(free - p.clean_est, 1)
    if p.train_expected < MIN_TRAIN_MIN and "export" in p.tail:
        p.notes.append("ngân sách chật: chưa dự trữ thời gian xuất ONNX")
        p.tail_total = round(p.tail_total - p.tail.pop("export"), 1)
        free = usable - p.tail_total - p.eval_set_est
        p.train_expected = round(free - p.gemini_cap - p.clean_est, 1)
    if p.train_expected < MIN_TRAIN_MIN:
        p.notes.append("ngân sách rất chật: rút ngắn phần huấn luyện")
    return p


def tail_total_now(plan, remaining_tail_stages):
    return sum(plan.tail.get(s, 0.0) for s in remaining_tail_stages)


def stage_deadline(now, hard_deadline, est_min, later_reserve_min, slack=1.6, floor_min=3.0):
    """Giờ kết thúc cho một bước: không quá `slack` lần ước tính, và luôn chừa chỗ cho các bước sau."""
    limit = now + max(est_min * slack, floor_min) * 60
    return min(limit, hard_deadline - later_reserve_min * 60)
