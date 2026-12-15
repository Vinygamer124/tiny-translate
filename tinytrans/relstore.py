"""Gọi `gh` để đọc/ghi GitHub Releases (kho lưu trạng thái của pipeline). Tương đương scripts/release.sh nhưng dùng được từ Python."""
import json
import os
import subprocess
import time


def _gh(args, check=True, capture=False, timeout=900):
    r = subprocess.run(["gh", *args], capture_output=capture, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])} lỗi ({r.returncode}): {(r.stderr or '')[-300:]}")
    return r


def exists(tag):
    return _gh(["release", "view", tag], check=False, capture=True).returncode == 0


def assets(tag):
    r = _gh(["release", "view", tag, "--json", "assets"], check=False, capture=True)
    if r.returncode != 0:
        return []
    return [a["name"] for a in json.loads(r.stdout).get("assets", [])]


def ensure(tag, prerelease=True):
    if not exists(tag):
        args = ["release", "create", tag, "--title", tag, "--notes", "storage for tiny-translate pipeline"]
        if prerelease:
            args.append("--prerelease")
        _gh(args)


def pull(tag, d, patterns=(), required=False):
    """Tải asset của release về thư mục d. Trả về True nếu lệnh thành công."""
    os.makedirs(d, exist_ok=True)
    args = ["release", "download", tag, "--dir", d, "--clobber"]
    for p in patterns:
        args += ["--pattern", p]
    r = _gh(args, check=False, capture=True)
    if r.returncode != 0:
        msg = f"release '{tag}' không tồn tại hoặc rỗng: {(r.stderr or '').strip()[-160:]}"
        if required:
            raise RuntimeError(msg)
        print("[warn]", msg)
        return False
    return True


def push(tag, files, retries=3):
    files = [f for f in files if os.path.exists(f)]
    if not files:
        return False
    ensure(tag)
    for i in range(retries):
        r = _gh(["release", "upload", tag, *files, "--clobber"], check=False, capture=True, timeout=1800)
        if r.returncode == 0:
            return True
        print(f"[warn] upload '{tag}' lỗi lần {i + 1}: {(r.stderr or '')[-200:]}")
        time.sleep(10 * (i + 1))
    return False


def prune(tag, prefix, keep):
    """Giữ `keep` asset mới nhất có tên bắt đầu bằng prefix (tên chứa thời gian nên sort theo tên là sort theo thời gian)."""
    names = sorted(n for n in assets(tag) if n.startswith(prefix))
    for n in names[:-keep] if keep > 0 else names:
        _gh(["release", "delete-asset", tag, n, "--yes"], check=False, capture=True)


def create_release(tag, title, notes_file, files):
    args = ["release", "create", tag, "--title", title, "--notes-file", notes_file, *[f for f in files if os.path.exists(f)]]
    return _gh(args, check=False, capture=True, timeout=1800)
