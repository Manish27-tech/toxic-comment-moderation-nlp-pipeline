"""Text statistics and lexicon helpers shared by data and inference."""

from __future__ import annotations

import re

from .config import TOXIC_WORDS

EMOJIS = ["🙂", "👍", "🎉", "🙄", "🔥", "💀"]
WORD_RE = re.compile(r"[A-Za-z']+")


def compute_text_stats(text: str) -> dict:
    letters = [char for char in text if char.isalpha()]
    caps = [char for char in text if char.isupper()]
    words = WORD_RE.findall(text.lower())
    return {
        "comment_length": len(text),
        "word_count": len(words),
        "caps_ratio": round(len(caps) / max(len(letters), 1), 4),
        "exclamation_count": text.count("!"),
        "second_person": int(
            any(word in {"you", "your", "you're", "youre", "yourself"} for word in words)
        ),
        "url_count": len(re.findall(r"https?://", text)),
        "emoji_count": sum(text.count(emoji) for emoji in EMOJIS),
    }


def profanity_hits(text: str) -> list[str]:
    lowered = text.lower()
    return sorted(word for word in TOXIC_WORDS if word in lowered)
