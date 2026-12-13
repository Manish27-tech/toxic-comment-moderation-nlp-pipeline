"""Text statistics and lexicon helpers."""

from __future__ import annotations

from src.text import compute_text_stats, profanity_hits


def test_stats_count_words_and_characters():
    stats = compute_text_stats("Thanks for the clear migration notes.")
    assert stats["comment_length"] == 37
    assert stats["word_count"] == 6
    assert stats["caps_ratio"] == 0.0323


def test_stats_detect_shouting_and_exclamations():
    stats = compute_text_stats("THIS IS TERRIBLE!!!")
    assert stats["caps_ratio"] > 0.8
    assert stats["exclamation_count"] == 3


def test_stats_detect_second_person_and_links():
    stats = compute_text_stats("Could you share your source? https://example.com/benchmark")
    assert stats["second_person"] == 1
    assert stats["url_count"] == 1


def test_stats_detect_emoji():
    stats = compute_text_stats("Nice work 👍")
    assert stats["emoji_count"] == 1


def test_profanity_hits_are_sorted_and_deduplicated():
    hits = profanity_hits("You idiot, this garbage is pathetic. Idiot.")
    assert hits == ["garbage", "idiot", "pathetic"]


def test_civil_text_has_no_profanity():
    assert profanity_hits("Thanks for the thoughtful write-up.") == []
