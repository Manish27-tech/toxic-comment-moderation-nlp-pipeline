"""Permutation importance, risk bands, moderation flags and token cues."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import FEATURE_GROUPS, TEXT_COLUMN
from .text import compute_text_stats, profanity_hits


def permutation_importance_table(
    model,
    features,
    target,
    n_repeats: int = 4,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    result = permutation_importance(
        model,
        features,
        target,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    group_of = {
        feature: group
        for group, group_features in FEATURE_GROUPS.items()
        for feature in group_features
    }
    rows = [
        {
            "feature": feature,
            "group": group_of.get(feature, "other"),
            "importance": round(float(importance), 4),
        }
        for feature, importance in zip(features.columns, result.importances_mean, strict=True)
    ]
    rows.sort(key=lambda row: row["importance"], reverse=True)
    groups: dict[str, float] = {}
    for row in rows:
        groups[row["group"]] = groups.get(row["group"], 0.0) + max(row["importance"], 0.0)
    total = sum(groups.values()) or 1.0
    group_rows = [
        {"group": group, "importance": round(value, 4), "share": round(value / total, 4)}
        for group, value in groups.items()
    ]
    group_rows.sort(key=lambda row: row["importance"], reverse=True)
    return group_rows, rows


def risk_band(probability: float) -> str:
    if probability < 0.20:
        return "low"
    if probability < 0.50:
        return "moderate"
    if probability < 0.75:
        return "high"
    return "critical"


def profile_flags(text: str) -> list[str]:
    stats = compute_text_stats(text)
    flags = []
    words = profanity_hits(text)
    if words:
        shown = ", ".join(words[:3])
        flags.append(f"profanity: {shown}")
    if stats["caps_ratio"] >= 0.40:
        flags.append("shouting (all caps)")
    if stats["exclamation_count"] >= 2:
        flags.append("multiple exclamation marks")
    if stats["second_person"]:
        flags.append("second-person address")
    if stats["url_count"] > 0:
        flags.append("contains a link")
    if stats["comment_length"] < 60:
        flags.append("very short comment")
    if stats["emoji_count"] > 0:
        flags.append("contains emoji")
    if stats["word_count"] >= 60:
        flags.append("long comment")
    return flags


def _classifier_weights(model) -> tuple[object, object, object]:
    if "preprocess" not in model.named_steps:
        return model.named_steps["word"], model.named_steps["clf"], None
    preprocess = model.named_steps["preprocess"]
    word = preprocess.named_transformers_["word"]
    classifier = model.named_steps["clf"]
    weights = getattr(classifier, "coef_", None)
    if weights is None and hasattr(classifier, "feature_log_prob_"):
        weights = (classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]).reshape(1, -1)
    if weights is None and hasattr(classifier, "calibrated_classifiers_"):
        estimator = getattr(classifier.calibrated_classifiers_[0], "estimator", None)
        weights = getattr(estimator, "coef_", None)
    return word, classifier, weights


def token_cues(model, text: str, top_n: int = 8) -> list[dict]:
    word, _, weights = _classifier_weights(model)
    if weights is None:
        return []
    vector = word.transform([text])
    names = word.get_feature_names_out()
    word_count = len(names)
    coefficients = weights[0][:word_count]
    row = vector.tocoo()
    cues = [
        {"token": str(names[column]), "weight": round(float(value * coefficients[column]), 4)}
        for column, value in zip(row.col, row.data, strict=True)
    ]
    cues.sort(key=lambda item: abs(item["weight"]), reverse=True)
    return cues[:top_n]


def save_feature_importance(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#b25768", "#3f5d7a", "#c98a4b"]
    bars = ax.barh(
        [row["group"].replace("_", " ").title() for row in groups][::-1],
        [row["share"] for row in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of positive permutation importance")
    ax.set_title("Lexical vs style signals in moderation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


__all__ = [
    "TEXT_COLUMN",
    "permutation_importance_table",
    "profile_flags",
    "risk_band",
    "save_feature_importance",
    "save_group_importance",
    "token_cues",
]
