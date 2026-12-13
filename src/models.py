"""Candidate moderation classifiers and stratified cross-validation."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .config import RANDOM_STATE
from .features import build_pipeline, build_text_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=2.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "linear_svm": build_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=0.8, class_weight="balanced", random_state=random_state),
                cv=3,
            )
        ),
        "sgd_log_loss": build_pipeline(
            SGDClassifier(
                loss="log_loss",
                alpha=1e-5,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "multinomial_nb": build_text_pipeline(MultinomialNB(alpha=0.5)),
    }


def cross_validate_models(models: dict, features, target, cv_folds: int = 3) -> dict:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "toxic_f1": "f1",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, features, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(scores["test_accuracy"].mean()), 4),
            "balanced_accuracy": round(float(scores["test_balanced_accuracy"].mean()), 4),
            "toxic_f1": round(float(scores["test_toxic_f1"].mean()), 4),
            "macro_f1": round(float(scores["test_macro_f1"].mean()), 4),
            "roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "pr_auc": round(float(scores["test_pr_auc"].mean()), 4),
            "pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
            "fit_seconds": round(float(scores["fit_time"].mean()), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "roc_auc") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
