"""Hằng số dùng chung: 16 ngôn ngữ cố định, token đặc biệt, kiểm tra hệ chữ."""
import re
import yaml

# THỨ TỰ NÀY LÀ HỢP ĐỒNG VỚI APP: index không được đổi.
LANGS = ["en", "vi", "ja", "ko", "zh", "th", "id", "es", "pt", "fr", "de", "ru", "hi", "ar", "tr", "it"]
NAMES = {
    "en": "English", "vi": "Tiếng Việt", "ja": "日本語", "ko": "한국어", "zh": "中文", "th": "ไทย",
    "id": "Indonesia", "es": "Español", "pt": "Português", "fr": "Français", "de": "Deutsch",
    "ru": "Русский", "hi": "हिन्दी", "ar": "العربية", "tr": "Türkçe", "it": "Italiano",
}
PAD, UNK, BOS, EOS = 0, 1, 2, 3
WIDE = {"ja", "zh", "ko", "th"}  # không có khoảng trắng / tỉ lệ độ dài khác hẳn

_SCRIPT = {k: re.compile(v) for k, v in {
    "ja": r"[\u3040-\u30ff\u4e00-\u9fff\uff66-\uff9f]",
    "ko": r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]",
    "zh": r"[\u4e00-\u9fff]",
    "th": r"[\u0e00-\u0e7f]",
    "hi": r"[\u0900-\u097f]",
    "ar": r"[\u0600-\u06ff\u0750-\u077f]",
    "ru": r"[\u0400-\u04ff]",
}.items()}
_LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")


def tag(lang):
    return f"<2{lang}>"


def script_ratio(text, lang):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    pat = _SCRIPT.get(lang, _LATIN)
    return sum(1 for c in letters if pat.match(c)) / len(letters)


def tag_ids(sp):
    return {l: sp.piece_to_id(tag(l)) for l in LANGS}


def load_config(path="config/config.yml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
