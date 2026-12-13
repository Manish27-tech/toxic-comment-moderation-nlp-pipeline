"""FastAPI moderation endpoints."""

from __future__ import annotations


def test_health_reports_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "logistic_regression"


def test_classes_endpoint_lists_labels(client):
    payload = client.get("/api/classes").json()
    assert payload["classes"] == {"0": "civil", "1": "toxic"}
    assert payload["threshold"] == 0.5


def test_model_endpoint_returns_metadata(client):
    payload = client.get("/api/model").json()
    for key in ("best_model", "metrics", "group_importance", "feature_importance", "examples"):
        assert key in payload
    assert payload["metrics"]["accuracy"] > 0


def test_examples_endpoint_returns_reference_comments(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) >= 2
    assert all("profile" in example for example in payload["examples"])


def test_predict_endpoint_returns_verdict(client):
    response = client.post(
        "/api/predict",
        json={"text": "You are a pathetic idiot and your roadmap take is garbage."},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] in (0, 1)
    assert payload["prediction"] in {"civil", "toxic"}
    assert 0.0 <= payload["probability"] <= 1.0
    assert isinstance(payload["profile_flags"], list)
    assert isinstance(payload["top_tokens"], list)
    assert payload["text_stats"]["comment_length"] > 0


def test_batch_endpoint_scores_multiple_comments(client):
    response = client.post(
        "/api/predict/batch",
        json={
            "comments": [
                {"text": "Thanks for the helpful migration notes."},
                {"text": "Shut up, you clown. This take is worthless."},
            ]
        },
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_rejects_blank_text(client):
    response = client.post("/api/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_rejects_missing_text(client):
    assert client.post("/api/predict", json={}).status_code == 422


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict/batch", json={"comments": []}).status_code == 422


def test_index_serves_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Comment / Watch" in response.text
