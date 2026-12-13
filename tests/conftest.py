"""Shared fixtures for the moderation tests."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.api import create_app
from src.config import TARGET
from src.data import split_features_target
from src.evaluate import evaluate_model
from src.explain import permutation_importance_table, profile_flags, risk_band, token_cues
from src.features import build_pipeline
from src.generator import build_dataset


@pytest.fixture(scope="session")
def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(build_dataset(train_rows=600, test_rows=150, seed=7))


@pytest.fixture(scope="session")
def fitted_model(sample_frame: pd.DataFrame):
    train = sample_frame[sample_frame["split"] == "train"]
    features, target = split_features_target(train)
    model = build_pipeline(
        LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=0)
    )
    model.fit(features, target)
    return model


@pytest.fixture(scope="session")
def model_payload(sample_frame: pd.DataFrame, fitted_model) -> dict:
    train = sample_frame[sample_frame["split"] == "train"]
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    metrics = evaluate_model(fitted_model, features, target)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=2, random_state=0
    )

    examples = []
    for label in (0, 1):
        record = train[train[TARGET] == label].iloc[0]
        text = str(record["text"])
        probability = float(fitted_model.predict_proba(features.iloc[[0]])[0, 1])
        examples.append(
            {
                "profile": {
                    "text": text,
                    "comment_length": int(record["comment_length"]),
                    "word_count": int(record["word_count"]),
                    "caps_ratio": float(record["caps_ratio"]),
                },
                "label": int(label),
                "verdict": "civil" if label == 0 else "toxic",
                "predicted": int(probability >= 0.5),
                "predicted_verdict": "civil" if probability < 0.5 else "toxic",
                "probability": round(probability, 4),
                "risk_band": risk_band(probability),
                "profile_flags": profile_flags(text),
                "token_cues": token_cues(fitted_model, text, top_n=6),
            }
        )

    return {
        "model": fitted_model,
        "best_model": "logistic_regression",
        "class_names": {0: "civil", 1: "toxic"},
        "threshold": 0.5,
        "metrics": metrics,
        "cv_scores": {},
        "group_importance": groups,
        "feature_importance": rows,
        "examples": examples,
        "trained_at": "2026-12-13T00:00:00+00:00",
    }


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, model_payload) -> str:
    path = tmp_path_factory.mktemp("artifacts") / "model.joblib"
    joblib.dump(model_payload, path)
    return str(path)


@pytest.fixture()
def client(model_path: str) -> TestClient:
    return TestClient(create_app(model_path))
