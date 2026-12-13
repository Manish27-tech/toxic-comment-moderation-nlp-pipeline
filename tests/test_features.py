"""Feature preprocessing shapes and manifest."""

from __future__ import annotations

from src.config import STAT_FEATURES, TEXT_COLUMN
from src.features import (
    build_pipeline,
    build_preprocessor,
    build_text_pipeline,
    char_vectorizer,
    feature_manifest,
    word_vectorizer,
)


def test_word_vectorizer_uses_expected_ngrams():
    vectorizer = word_vectorizer()
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.lowercase is True


def test_char_vectorizer_uses_character_ngrams():
    vectorizer = char_vectorizer()
    assert vectorizer.analyzer == "char_wb"
    assert vectorizer.ngram_range == (3, 5)


def test_preprocessor_encodes_text_and_stats(sample_frame):
    train = sample_frame[sample_frame["split"] == "train"]
    matrix = build_preprocessor().fit_transform(train)
    assert matrix.shape[0] == len(train)
    assert matrix.shape[1] > len(STAT_FEATURES)


def test_text_pipeline_ignores_numeric_columns(sample_frame):
    from sklearn.linear_model import LogisticRegression

    train = sample_frame[sample_frame["split"] == "train"]
    pipeline = build_text_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(train, train["toxic"])
    assert TEXT_COLUMN in feature_manifest()["text"]["column"]


def test_full_pipeline_fits_and_predicts(sample_frame, fitted_model):
    train = sample_frame[sample_frame["split"] == "train"]
    probabilities = fitted_model.predict_proba(train)
    assert probabilities.shape == (len(train), 2)
    assert ((probabilities >= 0).all()) and ((probabilities <= 1).all())


def test_build_pipeline_returns_pipeline(sample_frame):
    from sklearn.linear_model import LogisticRegression

    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    assert hasattr(pipeline, "named_steps")
    assert "preprocess" in pipeline.named_steps


def test_feature_manifest_documents_inputs():
    manifest = feature_manifest()
    assert manifest["text"]["column"] == TEXT_COLUMN
    assert manifest["stats"]["features"] == STAT_FEATURES
    assert manifest["feature_count"] == len(STAT_FEATURES) + 1
