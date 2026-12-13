"""Tải song ngữ en<->X từ OPUS-100 (Hugging Face). Mỗi cặp/split một file .jsonl.gz: {"en":..., "x":...}."""
import argparse
import gzip
import json
import os
import sys

from datasets import load_dataset

from .common import LANGS, load_config


def dump(dataset, x, split, path, limit):
    cfg_name = "-".join(sorted(["en", x]))  # OPUS-100 đặt tên cặp theo thứ tự abc: "ar-en", "en-vi"
    n = 0
    try:
        ds = load_dataset(dataset, cfg_name, split=split, streaming=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for ex in ds:
                t = ex["translation"]
                f.write(json.dumps({"en": t["en"], "x": t[x]}, ensure_ascii=False) + "\n")
                n += 1
                if limit and n >= limit:
                    break
    except Exception as e:  # một số cặp có thể thiếu split
        print(f"[warn] {cfg_name}/{split}: {e}", file=sys.stderr)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["all"])
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--config", default="config/config.yml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    limit = a.max_pairs or cfg["data"]["max_pairs_per_lang"]
    langs = LANGS[1:] if a.lang == ["all"] else a.lang
    os.makedirs(a.out, exist_ok=True)
    for x in langs:
        for split, lim in (("train", limit), ("validation", 2000), ("test", 2000)):
            p = f"{a.out}/en-{x}.{split}.jsonl.gz"
            n = dump(cfg["data"]["opus_dataset"], x, split, p, lim)
            print(f"en-{x} {split}: {n}")
            if n == 0 and os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
