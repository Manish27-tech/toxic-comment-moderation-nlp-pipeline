"""Risk banding, flags, token cues and importance reports."""

from __future__ import annotations

import json

from src.data import split_features_target
from src.explain import (
    permutation_importance_table,
    profile_flags,
    risk_band,
    save_feature_importance,
    save_group_importance,
    token_cues,
)


def test_risk_band_boundaries():
    assert risk_band(0.0) == "low"
    assert risk_band(0.19) == "low"
    assert risk_band(0.2) == "moderate"
    assert risk_band(0.49) == "moderate"
    assert risk_band(0.5) == "high"
    assert risk_band(0.74) == "high"
    assert risk_band(0.75) == "critical"
    assert risk_band(0.99) == "critical"


def test_profile_flags_detect_hostile_style():
    text = "YOU ARE AN IDIOT AND YOUR GARBAGE TAKE IS PATHETIC!!! https://example.com"
    flags = profile_flags(text)
    assert any(flag.startswith("profanity:") for flag in flags)
    assert "shouting (all caps)" in flags
    assert "multiple exclamation marks" in flags
    assert "contains a link" in flags


def test_profile_flags_are_quiet_for_civil_text():
    flags = profile_flags("Thanks for the detailed write-up; the examples made sense.")
    assert "shouting (all caps)" not in flags
    assert not any(flag.startswith("profanity:") for flag in flags)


def test_token_cues_return_weighted_tokens(fitted_model):
    cues = token_cues(fitted_model, "This garbage take is pathetic and idiotic.", top_n=5)
    assert 0 < len(cues) <= 5
    tokens = [cue["token"] for cue in cues]
    assert len(tokens) == len(set(tokens))
    assert all(isinstance(cue["weight"], float) for cue in cues)


def test_permutation_importance_covers_every_column(sample_frame, fitted_model):
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=1, random_state=0
    )
    assert {row["feature"] for row in rows} == set(features.columns)
    assert abs(sum(group["share"] for group in groups) - 1.0) < 0.01
    assert rows == sorted(rows, key=lambda row: row["importance"], reverse=True)


def test_importance_artifacts_are_written(tmp_path):
    groups = [
        {"group": "lexical", "importance": 0.2, "share": 0.9},
        {"group": "style", "importance": 0.02, "share": 0.1},
    ]
    rows = [{"feature": "text", "group": "lexical", "importance": 0.2}]
    csv_path = save_feature_importance(rows, tmp_path / "importance.csv")
    png_path = save_group_importance(groups, tmp_path / "groups.png")
    assert csv_path.exists() and png_path.exists()
    assert "text" in csv_path.read_text(encoding="utf-8")
    json.dumps(rows)
