"""Binary evaluation metrics and report figures."""

from __future__ import annotations

from src.data import split_features_target
from src.evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
    save_roc_curve,
)


def _test_split(sample_frame):
    test = sample_frame[sample_frame["split"] == "test"]
    return split_features_target(test)


def test_evaluate_model_reports_binary_metrics(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "false_positive_rate",
        "false_negative_rate",
    ):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["threshold"] == 0.5


def test_confusion_matrix_matches_holdout_size(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    matrix = metrics["confusion_matrix"]
    assert len(matrix) == 2 and all(len(row) == 2 for row in matrix)
    assert sum(sum(row) for row in matrix) == len(target)


def test_per_class_report_has_both_classes(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    assert [row["name"] for row in metrics["per_class"]] == ["civil", "toxic"]
    assert sum(row["support"] for row in metrics["per_class"]) == len(target)


def test_high_threshold_lowers_alert_rate(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    low = evaluate_model(fitted_model, features, target, threshold=0.3)
    high = evaluate_model(fitted_model, features, target, threshold=0.8)
    assert high["alert_rate"] <= low["alert_rate"]


def test_report_artifacts_are_written(sample_frame, fitted_model, tmp_path):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    scores = {"logistic_regression": {"balanced_accuracy": 0.9, "roc_auc": 0.91}}
    files = [
        save_confusion_matrix(metrics["confusion_matrix"], tmp_path / "cm.png"),
        save_class_metrics(metrics["per_class"], tmp_path / "classes.png"),
        save_cv_comparison(scores, tmp_path / "cv.png"),
        save_roc_curve(fitted_model, features, target, tmp_path / "roc.png"),
    ]
    for path in files:
        assert path.exists() and path.stat().st_size > 0
