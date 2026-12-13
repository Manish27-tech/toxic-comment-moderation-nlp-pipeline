"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.predict import ModerationPredictor, load_predictor


def test_predict_record_returns_expected_fields(model_payload):
    predictor = ModerationPredictor(model_payload)
    result = predictor.predict_record({"text": "You are an idiot and this post is garbage."})
    assert set(result) >= {
        "label",
        "prediction",
        "probability",
        "risk_band",
        "confidence",
        "profile_flags",
        "top_drivers",
        "top_tokens",
        "text_stats",
    }
    assert result["prediction"] in {"civil", "toxic"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["risk_band"] in {"low", "moderate", "high", "critical"}
    assert result["text_stats"]["word_count"] > 0


def test_predict_batch_preserves_order(model_payload):
    predictor = ModerationPredictor(model_payload)
    texts = [
        "Thanks for the careful review and the migration notes.",
        "This is pathetic garbage and you should shut up.",
        "Could you share the benchmark source?",
    ]
    results = predictor.predict_records([{"text": text} for text in texts])
    assert len(results) == len(texts)
    assert all(0.0 <= result["probability"] <= 1.0 for result in results)


def test_predict_empty_batch_returns_empty(model_payload):
    assert ModerationPredictor(model_payload).predict_records([]) == []


def test_info_exposes_model_metadata(model_payload):
    info = ModerationPredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["threshold"] == 0.5
    assert info["class_names"] == {"0": "civil", "1": "toxic"}
    assert info["metrics"]["accuracy"] > 0


def test_load_predictor_reads_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    assert predictor.predict_record({"text": "A calm and useful comment."})["label"] in (0, 1)


def test_missing_artifact_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")
