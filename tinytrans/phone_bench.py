"""Bước 4 — benchmark điện thoại yếu / trung bình / mạnh GIẢ ĐỊNH, KHÔNG dùng ONNX: chạy BẢN ĐẦY ĐỦ (fp32, trọng số EMA) bằng PyTorch
với KV-cache, mỗi hồ sơ máy trong MỘT tiến trình riêng (giới hạn số nhân CPU + số luồng, đo RAM đỉnh và thời gian nạp sạch).

Cách tính điểm KHÁC bản đo int8 của workflow 08 (08: ước tính ms rồi chỉ đánh dấu đạt/không đạt theo một ngân sách chung):
  est_ms     = ms đo trên runner × hệ số chậm của hồ sơ × hệ số phạt fp32 (fp32 bị nghẽn băng thông RAM trên máy yếu nặng hơn int8)
  điểm trễ   = 100 × min(1, ngân_sách_ms / est_ms)              (ngân sách riêng từng hồ sơ)
  điểm RAM   = 100 × min(1, ngân_sách_RAM / RAM_mô_hình_ước_tính)
  điểm máy   = 0.65 × điểm trễ + 0.35 × điểm RAM  (liên tục 0-100, không phải đạt/không)
  điểm chung = trung bình có trọng số theo hồ sơ (máy yếu/trung bình nặng hơn vì là đối tượng chính)
Mọi hệ số là GIẢ ĐỊNH (config: auto.phone_full) — runner là x86, điện thoại là ARM; hãy hiệu chỉnh bằng một lần đo trên máy thật.
"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

from .common import load_config
from .bench_onnx import BUCKETS, pick_sentences


def make_slim(ckpt, path):
    """Ghi bản đầy đủ gọn (chỉ trọng số EMA fp32, không có optimizer) — đúng thứ sẽ đóng gói; trả về dung lượng MB."""
    import torch
    from .model import load_ema
    m, ck = load_ema(ckpt)
    torch.save({"state": m.state_dict(), "mcfg": ck["mcfg"], "vocab": ck["vocab"]}, path)
    return os.path.getsize(path) / 1e6


# ------------------------------------------------------------------ worker (1 hồ sơ = 1 tiến trình)
def worker(a):
    os.sched_setaffinity(0, set(int(x) for x in a.cpus.split(",")))
    import torch
    import sentencepiece as spm
    torch.set_num_threads(a.threads)
    from .common import EOS, LANGS, PAD, tag_ids
    from .fastdec import greedy_kv
    from .model import build
    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    t0 = time.perf_counter()
    ck = torch.load(a.slim, map_location="cpu", weights_only=False)
    model = build(ck["vocab"], ck["mcfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    sp = spm.SentencePieceProcessor(model_file=a.spm)
    tags, ml = tag_ids(sp), ck["mcfg"]["max_len"]
    ban = [tags[l] for l in LANGS]
    sents = json.load(open(a.sents, encoding="utf-8"))
    prep = [([tags[s["to"]]] + sp.encode(s["text"])[: ml - 3] + [EOS], s["bucket"]) for s in sents]

    def run(ids):
        ys = greedy_kv(model, torch.tensor([ids]), ban, min(ml, len(ids) * 2 + 10))[0].tolist()
        ys = ys[: ys.index(EOS)] if EOS in ys else ys
        return len([t for t in ys if t != PAD])

    for ids, _ in prep[:2]:  # khởi động
        run(ids)
    rec = []
    for ids, b in prep:
        ts, ntok = [], 0
        for _ in range(a.repeats):
            t = time.perf_counter()
            ntok = run(ids)
            ts.append((time.perf_counter() - t) * 1000)
        rec.append({"bucket": b, "src_tokens": len(ids), "out_tokens": ntok, "ms": statistics.median(ts)})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print("RESULT " + json.dumps({"load_ms": load_ms, "peak_rss_mb": peak, "base_rss_mb": base_rss, "rec": rec}))


def run_worker(slim, spm_path, threads, cpus, sents_path, repeats, timeout):
    cmd = [sys.executable, "-m", "tinytrans.phone_bench", "--worker", "--slim", slim, "--spm", spm_path, "--threads", str(threads),
           "--cpus", ",".join(map(str, cpus)), "--sents", sents_path, "--repeats", str(repeats)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(30, timeout))
    except subprocess.TimeoutExpired:
        return {"error": "quá thời gian"}
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
    if r.returncode != 0 or not line:
        return {"error": (r.stderr or r.stdout)[-400:]}
    return json.loads(line[7:])


# ------------------------------------------------------------------ tính điểm
def score_profile(res, prof, pf):
    """res: kết quả worker; prof: hồ sơ (threads, slowdown); pf: tham số điểm fp32 (fp32_penalty, budget_ms, ram_budget_mb)."""
    rec = res["rec"]
    by = {b: [x["ms"] for x in rec if x["bucket"] == b] for b, _, _ in BUCKETS}
    mean = statistics.mean(x["ms"] for x in rec)
    toks, ms = sum(x["out_tokens"] for x in rec), sum(x["ms"] for x in rec)
    model_rss = max(res["peak_rss_mb"] - res["base_rss_mb"], 1.0)
    est_ms = mean * prof["slowdown"] * pf["fp32_penalty"]
    est_ram = model_rss * pf.get("ram_overhead", 2.0)
    lat = 100.0 * min(1.0, pf["budget_ms"] / max(est_ms, 1e-9))
    mem = 100.0 * min(1.0, pf["ram_budget_mb"] / max(est_ram, 1e-9))
    return {"ms_ngan": statistics.mean(by["ngan"]) if by["ngan"] else None, "ms_vua": statistics.mean(by["vua"]) if by["vua"] else None,
            "ms_dai": statistics.mean(by["dai"]) if by["dai"] else None, "ms_tb": mean,
            "p90_ms": sorted(x["ms"] for x in rec)[int(0.9 * (len(rec) - 1))], "tok_s": toks / (ms / 1000) if ms else 0.0,
            "load_ms": res["load_ms"], "rss_model_mb": model_rss, "est_ram_mb": est_ram,
            "est_ms": est_ms, "lat_score": lat, "mem_score": mem, "score": 0.65 * lat + 0.35 * mem,
            "ok": bool(est_ms <= pf["budget_ms"] and est_ram <= pf["ram_budget_mb"])}


def run_bench(ckpt, data, out, cfg, scale, deadline):
    os.makedirs(out, exist_ok=True)
    slim = f"{out}/slim.pt"
    size = make_slim(ckpt, slim)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f"{data}/spm.model")
    bc, pfc = cfg["bench"], cfg["auto"]["phone_full"]
    n = max(9, int(bc["n_sentences"] * scale))
    repeats = max(1, int(round(bc["repeats"] * (1.0 if scale >= 0.7 else 0.67))))
    sents = pick_sentences(data, sp, n)
    sp_path = f"{out}/bench_sentences.json"
    json.dump(sents, open(sp_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    avail = sorted(os.sched_getaffinity(0))
    cpu = "?"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    print(f"runner: {len(avail)} nhân; {len(sents)} câu; bản đầy đủ fp32 {size:.1f} MB (không ONNX)")
    profiles, wsum, tot = {}, 0.0, 0.0
    for prof in bc["profiles"]:
        pf = pfc["profiles"][prof["name"]]
        if time.time() > deadline - 20:
            profiles[prof["name"]] = {"label": prof["label"], "skipped": "hết thời gian"}
            continue
        threads = min(prof["threads"], len(avail))
        print(f"== {prof['name']} ({threads} nhân, ×{prof['slowdown']}, phạt fp32 ×{pf['fp32_penalty']})")
        res = run_worker(slim, f"{data}/spm.model", threads, avail[:threads], sp_path, repeats, deadline - time.time())
        if "error" in res:
            profiles[prof["name"]] = {"label": prof["label"], "error": res["error"]}
            print("   lỗi:", res["error"])
            continue
        s = score_profile(res, prof, pf)
        s.update({"label": prof["label"], "threads": threads, "slowdown": prof["slowdown"], "fp32_penalty": pf["fp32_penalty"],
                  "budget_ms": pf["budget_ms"], "ram_budget_mb": pf["ram_budget_mb"], "clamped": threads < prof["threads"]})
        profiles[prof["name"]] = s
        w = pfc["weights"].get(prof["name"], 1.0)
        wsum += w; tot += w * s["score"]
        print(f"   ms TB {s['ms_tb']:.0f} → ước tính ĐT {s['est_ms']:.0f} ms (ngân sách {pf['budget_ms']}) · RAM ~{s['est_ram_mb']:.0f} MB · điểm {s['score']:.1f}")
    out_d = {"runner_cpu": cpu, "runner_cores": len(avail), "full_size_mb": round(size, 1), "n_sentences": len(sents), "repeats": repeats,
             "profiles": profiles, "phone_score": round(tot / wsum, 1) if wsum else None}
    json.dump(out_d, open(f"{out}/phone_bench.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    try:
        os.remove(slim)
    except OSError:
        pass
    return out_d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--slim"); ap.add_argument("--spm"); ap.add_argument("--threads", type=int)
    ap.add_argument("--cpus"); ap.add_argument("--sents"); ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.worker:
        worker(args)
