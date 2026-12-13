"""Binary moderation metrics and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import CLASS_LABELS, CLASS_NAMES


def evaluate_model(model, features, target, threshold: float = 0.5) -> dict:
    probabilities = model.predict_proba(features)[:, 1]
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(target, predicted, labels=CLASS_LABELS)
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    report = classification_report(
        target, predicted, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "label": label,
            "name": CLASS_NAMES[label],
            "precision": round(float(report[str(label)]["precision"]), 4),
            "recall": round(float(report[str(label)]["recall"]), 4),
            "f1": round(float(report[str(label)]["f1-score"]), 4),
            "support": int(report[str(label)]["support"]),
        }
        for label in CLASS_LABELS
    ]
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(target, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(target, predicted)), 4),
        "precision": round(float(precision_score(target, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(target, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(target, predicted, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(target, predicted, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(target, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(target, probabilities)), 4),
        "log_loss": round(float(log_loss(target, probabilities, labels=CLASS_LABELS)), 4),
        "false_positive_rate": round(float(false_positive / max(false_positive + true_negative, 1)), 4),
        "false_negative_rate": round(float(false_negative / max(false_negative + true_positive, 1)), 4),
        "alert_rate": round(float(predicted.mean()), 4),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def save_confusion_matrix(matrix: list[list[int]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    image = ax.imshow(values, cmap="RdPu")
    ax.set_xticks(range(2), ["civil", "toxic"])
    ax.set_yticks(range(2), ["civil", "toxic"])
    ax.set_xlabel("Predicted outcome")
    ax.set_ylabel("Observed outcome")
    ax.set_title("Holdout moderation confusion matrix")
    threshold = values.max() / 2 if values.max() else 0
    for row in range(2):
        for column in range(2):
            color = "white" if values[row, column] > threshold else "#2a1e24"
            ax.text(column, row, str(values[row, column]), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_class_metrics(per_class: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(per_class)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    positions = np.arange(len(frame))
    for offset, metric, color in [
        (-0.22, "precision", "#3f5d7a"),
        (0.0, "recall", "#b25768"),
        (0.22, "f1", "#c98a4b"),
    ]:
        ax.bar(positions + offset, frame[metric], width=0.22, label=metric.title(), color=color)
    ax.set_xticks(positions, frame["name"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Civil vs toxic quality")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_cv_comparison(scores: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for offset, metric, color in [
        (-0.18, "balanced_accuracy", "#3f5d7a"),
        (0.18, "roc_auc", "#b25768"),
    ]:
        values = [scores[name][metric] for name in names]
        bars = ax.bar(positions + offset, values, width=0.34, label=metric.replace("_", " ").title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(positions, [name.replace("_", " ").title() for name in names])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Cross-validation score")
    ax.set_title("Moderation model comparison")
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_roc_curve(model, features, target, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    probabilities = model.predict_proba(features)[:, 1]
    fpr, tpr, _ = roc_curve(target, probabilities)
    auc = roc_auc_score(target, probabilities)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot(fpr, tpr, color="#b25768", linewidth=2.0, label=f"ROC AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#c9b6bd", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC curve")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
