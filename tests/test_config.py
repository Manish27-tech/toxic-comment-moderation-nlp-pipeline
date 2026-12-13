"""Configuration invariants."""

from __future__ import annotations

from src.config import (
    CLASS_LABELS,
    CLASS_NAMES,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    STAT_FEATURES,
    TARGET,
    TEXT_COLUMN,
)


def test_feature_names_are_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_target_and_text_columns():
    assert TARGET == "toxic"
    assert TEXT_COLUMN == "text"
    assert TEXT_COLUMN in FEATURE_NAMES
    assert TARGET not in FEATURE_NAMES


def test_feature_groups_cover_every_input():
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert set(grouped) == set(FEATURE_NAMES)
    assert len(grouped) == len(set(grouped))


def test_class_schema_and_stats():
    assert set(CLASS_NAMES) == set(CLASS_LABELS) == {0, 1}
    assert len(STAT_FEATURES) == 7
    assert set(STAT_FEATURES).isdisjoint({TEXT_COLUMN, TARGET})
