"""Arabic text normalisation with explicit levels so that its effect can be ablated."""
from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

LEVELS = ("none", "light", "heavy")


def normalize(text: str, level: str = "light") -> str:
    """Normalise a string.

    none  : only whitespace collapsing.
    light : drop URLs/mentions, tashkeel, tatweel; squeeze letter elongation
            (3+ repeats -> 2); map Arabic-Indic digits to ASCII.
            Dialectal spelling is kept intact, because spelling is the signal.
    heavy : light + unify alef forms, alef maqsura -> ya, ta marbuta -> ha,
            hamza-on-waw/ya -> bare. Can erase real dialectal cues
            (e.g. the ya/alef-maqsura spelling), so it is ablated, not default.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; choose from {LEVELS}")
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if level == "none":
        return _SPACES.sub(" ", text).strip()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(lambda m: m.group(1).replace("_", " "), text)
    text = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
    text = text.translate(_ARABIC_DIGITS)
    text = _REPEAT.sub(r"\1\1", text)
    if level == "heavy":
        text = re.sub("[إأآٱ]", "ا", text)
        text = text.replace("ى", "ي").replace("ة", "ه")
        text = text.replace("ؤ", "و").replace("ئ", "ي")
    return _SPACES.sub(" ", text).strip()


_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
# Country / nationality words that act as topical shortcuts rather than dialect cues.
PLACE_WORDS = [
    "الكويت", "كويت", "الكويتي", "الكويتية", "السعودية", "سعودي", "السعودي", "الامارات", "الإمارات", "قطر",
    "البحرين", "عمان", "الخليج", "الخليجي", "مصر", "المصري", "المصرية", "القاهرة", "سوريا", "لبنان", "الاردن",
    "الأردن", "فلسطين", "العراق", "تونس", "الجزائر", "المغرب", "ليبيا", "السودان", "اليمن", "المصريين",
    "الكويتيين", "السعوديين", "الجزيرة", "الاهلي", "الأهلي", "الزمالك",
]
_PLACE = re.compile(r"\b(?:[وفبلك]{0,2}(?:ال)?)?(?:" + "|".join(sorted({w.removeprefix("ال") for w in PLACE_WORDS}, key=len, reverse=True)) + r")\b")


def strip_punct(text: str) -> str:
    return _SPACES.sub(" ", _PUNCT.sub(" ", text)).strip()


def mask_places(text: str) -> str:
    return _PLACE.sub(" <PLACE> ", text)
