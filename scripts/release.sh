#!/usr/bin/env bash
# Dùng GitHub Releases làm kho lưu dữ liệu / checkpoint (mỗi asset <= 2 GB, miễn phí).
# Cần: biến môi trường GH_TOKEN, quyền contents: write.   Dùng:  source scripts/release.sh
set -euo pipefail

rel_ensure() {  # tag
  gh release view "$1" >/dev/null 2>&1 || \
    gh release create "$1" --title "$1" --notes "storage for tiny-translate pipeline" --prerelease
}

rel_pull() {    # tag dir [gh release download flags...]
  local tag="$1" dir="$2"; shift 2
  mkdir -p "$dir"
  gh release download "$tag" --dir "$dir" --clobber "$@" || echo "::warning::release '$tag' không tồn tại hoặc rỗng"
}

rel_push() {    # tag file...
  local tag="$1"; shift
  rel_ensure "$tag"
  gh release upload "$tag" "$@" --clobber
}
