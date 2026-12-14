"""Cân bằng dữ liệu khi train (chỉ numpy, không cần torch): xác suất chọn cặp theo ngôn ngữ và hướng dịch."""
import numpy as np

from .common import LANGS


def lang_ids(names):
    return [LANGS.index(l) for l in (names or []) if l in LANGS]


def sampling_cdf(al, bl, temp, focus_ids=(), boost=1.0):
    """CDF chọn cặp: nhiệt độ >1 ưu tiên ngôn ngữ ít dữ liệu; focus_ids được nhân thêm 'boost' (ngôn ngữ đang yếu)."""
    key = np.where(al != 0, al, bl)  # ngôn ngữ "không phải en" của cặp
    cnt = np.bincount(key, minlength=len(LANGS)).astype(np.float64)
    p = np.where(cnt > 0, cnt ** (1.0 / temp), 0)
    p /= p.sum()
    w = p[key] / cnt[key]
    if focus_ids and boost != 1.0:
        w = np.where(np.isin(al, list(focus_ids)) | np.isin(bl, list(focus_ids)), w * boost, w)
    cdf = np.cumsum(w)
    return cdf / cdf[-1]


def swap_prob(al, bl, p_en_to_x):
    """Xác suất đảo chiều (swap) cho từng cặp sao cho P(en -> X) = p_en_to_x ở các cặp có tiếng Anh; cặp chéo giữ 50/50.
    Quy ước: không swap = nguồn là A, đích là B; swap = nguồn là B, đích là A."""
    p = np.full(len(al), 0.5)
    p = np.where(al == 0, 1.0 - p_en_to_x, p)                # A là en: không swap -> en->X
    p = np.where((bl == 0) & (al != 0), p_en_to_x, p)        # B là en: swap -> en->X
    return p
