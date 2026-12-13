"""Synthetic comment generator behaviour."""

from __future__ import annotations

from src.config import CLASS_LABELS, FEATURE_NAMES, TARGET
from src.generator import build_dataset, label_counts


def test_build_dataset_returns_requested_rows():
    rows = build_dataset(train_rows=120, test_rows=30, seed=3)
    assert len(rows) == 150
    assert sum(row["split"] == "train" for row in rows) == 120
    assert sum(row["split"] == "test" for row in rows) == 30


def test_build_dataset_is_deterministic():
    first = build_dataset(train_rows=80, test_rows=20, seed=11)
    second = build_dataset(train_rows=80, test_rows=20, seed=11)
    assert first == second


def test_different_seeds_produce_different_rows():
    first = build_dataset(train_rows=60, test_rows=20, seed=1)
    second = build_dataset(train_rows=60, test_rows=20, seed=2)
    assert first != second


def test_every_comment_has_the_full_schema():
    rows = build_dataset(train_rows=40, test_rows=10, seed=5)
    expected = set(FEATURE_NAMES + [TARGET, "split", "comment_id"])
    for row in rows:
        assert set(row) == expected
        assert row[TARGET] in CLASS_LABELS
        assert row["text"].strip()
        assert 0 <= row["caps_ratio"] <= 1
        assert row["word_count"] >= 1


def test_label_counts_reports_both_splits():
    rows = build_dataset(train_rows=100, test_rows=40, seed=9)
    train_counts = label_counts(rows, "train")
    test_counts = label_counts(rows, "test")
    assert set(train_counts) == {"civil", "toxic"}
    assert sum(train_counts.values()) == 100
    assert sum(test_counts.values()) == 40
    assert sum(label_counts(rows).values()) == 140
