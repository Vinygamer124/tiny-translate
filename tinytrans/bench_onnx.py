"""Đo tốc độ các bản ONNX (fp32 / int8, có hoặc không KV-cache) dưới cấu hình giả lập điện thoại.

Giả lập = giới hạn số nhân CPU (sched_setaffinity) + số luồng ONNX Runtime theo từng hồ sơ máy (config: bench.profiles).
Mỗi (hồ sơ x bản model) chạy trong MỘT TIẾN TRÌNH RIÊNG để đo RAM đỉnh và thời gian nạp model sạch.

    python -m tinytrans.bench_onnx --models bench_models --data data/clean --out bench_out
"""
import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time

from .common import load_config

BUCKETS = [("ngan", 0, 10), ("vua", 11, 25), ("dai", 26, 10**9)]  # theo số token nguồn


def bucket_of(n):
    return next(b for b, lo, hi in BUCKETS if lo <= n <= hi)


def pick_sentences(data, sp, n, seed=1):
    rows = [json.loads(l) for l in open(f"{data}/test.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    per, out = max(1, n // len(BUCKETS)), []
    got = {b: 0 for b, _, _ in BUCKETS}
    for r in rows:
        b = bucket_of(len(sp.encode(r["a"])))
        if got[b] < per:
            got[b] += 1
            out.append({"text": r["a"], "to": r["b_lang"], "bucket": b})
    return out


# ------------------------------------------------------------------ worker
def worker(a):
    os.sched_setaffinity(0, set(int(x) for x in a.cpus.split(",")))  # trước khi tạo session: luồng ORT kế thừa
    from .infer_onnx import OnnxTranslator
    t0 = time.perf_counter()
    tr = OnnxTranslator(a.dir, a.variant, threads=a.threads)
    load_ms = (time.perf_counter() - t0) * 1000
    c = tr.cfg
    sents = json.load(open(a.sents, encoding="utf-8"))
    prepared = [([c["tags"][s["to"]]] + tr.sp.encode(s["text"])[: c["max_len"] - 3] + [c["eos"]], s["bucket"]) for s in sents]
    for ids, _ in prepared[:2]:  # khởi động
        tr.translate_ids(ids)
    rec = []
    for ids, b in prepared:
        ts, ntok = [], 0
        for _ in range(a.repeats):
            t = time.perf_counter()
            ntok = len(tr.translate_ids(ids))
            ts.append((time.perf_counter() - t) * 1000)
        rec.append({"bucket": b, "src_tokens": len(ids), "out_tokens": ntok, "ms": statistics.median(ts)})
    print("RESULT " + json.dumps({"load_ms": load_ms, "kv": tr.kv, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                  "rec": rec}))


# ------------------------------------------------------------------ orchestrator
def run_worker(model, prof, cpus, sents_path, repeats):
    cmd = [sys.executable, "-m", "tinytrans.bench_onnx", "--worker", "--dir", model["dir"], "--variant", model["variant"],
           "--threads", str(prof["threads"]), "--cpus", ",".join(map(str, cpus)), "--sents", sents_path, "--repeats", str(repeats)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
    if r.returncode != 0 or not line:
        return {"error": (r.stderr or r.stdout)[-400:]}
    return json.loads(line[7:])


def summarize(res, slow):
    rec = res["rec"]
    by = {b: [x["ms"] for x in rec if x["bucket"] == b] for b, _, _ in BUCKETS}
    toks, ms = sum(x["out_tokens"] for x in rec), sum(x["ms"] for x in rec)
    mean = statistics.mean(x["ms"] for x in rec)
    return {"ms_ngan": statistics.mean(by["ngan"]) if by["ngan"] else None,
            "ms_vua": statistics.mean(by["vua"]) if by["vua"] else None,
            "ms_dai": statistics.mean(by["dai"]) if by["dai"] else None,
            "ms_tb": mean, "p90_ms": sorted(x["ms"] for x in rec)[int(0.9 * (len(rec) - 1))],
            "tok_s": toks / (ms / 1000) if ms else 0, "load_ms": res["load_ms"], "rss_mb": res["peak_rss_mb"],
            "est_ms": mean * slow}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--models", default="bench_models")
    ap.add_argument("--data", default="data/clean")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--config", default="config/config.yml")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--only", default="", help="chỉ đo các bản này (tên thư mục, vd fp32,int8,int4); trống = tất cả")
    ap.add_argument("--dir"); ap.add_argument("--variant"); ap.add_argument("--threads", type=int)
    ap.add_argument("--cpus"); ap.add_argument("--sents")
    a = ap.parse_args()
    if a.worker:
        return worker(a)

    cfg = load_config(a.config)["bench"]
    n, repeats = a.n or cfg["n_sentences"], a.repeats or cfg["repeats"]
    os.makedirs(a.out, exist_ok=True)

    # các bản model: mỗi thư mục con của --models chứa config.json + *.onnx (giải nén từ zip phát hành)
    models = []
    for name in sorted(os.listdir(a.models)):
        d = f"{a.models}/{name}"
        if not os.path.exists(f"{d}/config.json"):
            continue
        variant = name.replace("-nocache", "")  # tên thư mục = tên biến thể (fp32, fp16, int8, int8pc, uint8, int4)
        mc = json.load(open(f"{d}/config.json", encoding="utf-8"))
        size = sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d) if f.endswith(".onnx")) / 1e6
        models.append({"name": name, "dir": d, "variant": variant, "kv": mc.get("kv_cache", False), "size_mb": size,
                       "label": f"{variant} {'KV-cache' if mc.get('kv_cache') else 'không cache'}"})
    if a.only.strip():
        keep = {x.strip() for x in a.only.split(",") if x.strip()}
        models = [m for m in models if m["name"] in keep or m["name"].replace("-nocache", "") in keep]
    if not models:
        raise SystemExit("Không tìm thấy bản ONNX nào trong " + a.models)
    # bản 'int8-nocache' trùng hệt bản int8 chính khi bản chính cũng không dùng cache -> bỏ
    if any(m["name"].endswith("nocache") for m in models):
        main_int8 = next((m for m in models if m["name"] == "int8"), None)
        if main_int8 and not main_int8["kv"]:
            models = [m for m in models if not m["name"].endswith("nocache")]

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f"{models[0]['dir']}/spm.model")
    sents = pick_sentences(a.data, sp, n)
    sents_path = f"{a.out}/bench_sentences.json"
    json.dump(sents, open(sents_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cnt = {b: sum(1 for s in sents if s["bucket"] == b) for b, _, _ in BUCKETS}
    avail = sorted(os.sched_getaffinity(0))
    print(f"runner: {len(avail)} nhân khả dụng; {len(sents)} câu {cnt}; {len(models)} bản model")

    results = {}
    for prof in cfg["profiles"]:
        threads = min(prof["threads"], len(avail))
        p = {**prof, "threads": threads}
        cpus = avail[:threads]
        results[prof["name"]] = {"profile": p, "clamped": threads < prof["threads"], "models": {}}
        for m in models:
            print(f"== {prof['name']} ({threads} nhân) · {m['label']}")
            res = run_worker(m, p, cpus, sents_path, repeats)
            if "error" in res:
                results[prof["name"]]["models"][m["name"]] = {"error": res["error"]}
                print("   lỗi:", res["error"])
                continue
            results[prof["name"]]["models"][m["name"]] = summarize(res, prof["slowdown"])

    cpu = "?"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    out = {"runner_cpu": cpu, "runner_cores": len(avail), "n_sentences": len(sents), "buckets": cnt, "repeats": repeats,
           "budget_ms": cfg["budget_ms"], "models": {m["name"]: {k: m[k] for k in ("label", "size_mb", "kv")} for m in models},
           "results": results}
    json.dump(out, open(f"{a.out}/bench.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    md = render(out)
    open(f"{a.out}/bench.md", "w", encoding="utf-8").write(md)
    print(md)


def f0(x):
    return "-" if x is None else f"{x:.0f}"


def render(o):
    L = [f"### Benchmark ONNX — giả lập điện thoại",
         f"Runner: `{o['runner_cpu']}`, {o['runner_cores']} nhân · {o['n_sentences']} câu (ngắn/vừa/dài: "
         f"{o['buckets'].get('ngan', 0)}/{o['buckets'].get('vua', 0)}/{o['buckets'].get('dai', 0)}), mỗi câu đo {o['repeats']} lần, lấy trung vị.",
         "> **Đo trên runner là số thật; cột 'Ước tính ĐT' = đo × hệ số giả định, không phải số đo trên điện thoại.** "
         "Runner là x86, điện thoại là ARM nên int8 vs fp32 có thể chênh khác. Hãy hiệu chỉnh bằng một lần đo trên máy thật.", ""]
    for name, r in o["results"].items():
        p = r["profile"]
        L += [f"#### {p['label']} — {p['threads']} luồng, hệ số ×{p['slowdown']}" + (" _(runner không đủ nhân, đã giảm)_" if r["clamped"] else ""),
              "| Bản | MB | Nạp (ms) | RAM đỉnh (MB) | ms ngắn | ms vừa | ms dài | ms TB | p90 | tok/s | Ước tính ĐT (ms) | ≤ ngân sách |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for mn, s in r["models"].items():
            meta = o["models"][mn]
            if "error" in s:
                L.append(f"| {meta['label']} | {meta['size_mb']:.1f} | lỗi: {s['error'][-80:]} |||||||||| ")
                continue
            ok = "✅" if s["est_ms"] <= o["budget_ms"] else "❌"
            L.append(f"| {meta['label']} | {meta['size_mb']:.1f} | {f0(s['load_ms'])} | {f0(s['rss_mb'])} | {f0(s['ms_ngan'])} | "
                     f"{f0(s['ms_vua'])} | {f0(s['ms_dai'])} | {f0(s['ms_tb'])} | {f0(s['p90_ms'])} | {s['tok_s']:.0f} | {f0(s['est_ms'])} | {ok} |")
        ms = {mn: s for mn, s in r["models"].items() if "error" not in s}
        i8 = next((s for mn, s in ms.items() if o["models"][mn]["label"].startswith("int8")), None)
        f32 = next((s for mn, s in ms.items() if o["models"][mn]["label"].startswith("fp32")), None)
        if i8 and f32:
            L.append(f"\nint8 so với fp32: **×{f32['ms_tb'] / i8['ms_tb']:.2f}** tốc độ (>1 là int8 nhanh hơn).")
        L.append("")
    L.append(f"Ngân sách ≤ {o['budget_ms']} ms/câu (ước tính). Hệ số giả định sửa trong `config/config.yml` → `bench.profiles`.")
    return "\n".join(L)


if __name__ == "__main__":
    main()
