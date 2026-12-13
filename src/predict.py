"""Inference for toxic-comment moderation."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import CLASS_NAMES, FEATURE_NAMES, MODEL_PATH
from .explain import profile_flags, risk_band, token_cues
from .text import compute_text_stats


class ModerationPredictor:
    def __init__(self, payload: dict):
        self.model = payload["model"]
        self.best_model = payload.get("best_model", "unknown")
        self.threshold = float(payload.get("threshold", 0.5))
        self.metrics = payload.get("metrics", {})
        self.groups = payload.get("group_importance", [])
        self.feature_importance = payload.get("feature_importance", [])
        self.examples = payload.get("examples", [])
        self.trained_at = payload.get("trained_at", "")
        self.class_names = {
            int(key): value for key, value in payload.get("class_names", CLASS_NAMES).items()
        }

    @classmethod
    def from_file(cls, path: str | Path = MODEL_PATH) -> "ModerationPredictor":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(model_path))

    @staticmethod
    def _frame(text: str) -> pd.DataFrame:
        stats = compute_text_stats(text)
        return pd.DataFrame([{"text": text, **stats}])[FEATURE_NAMES]

    def predict_records(self, records: list[dict]) -> list[dict]:
        if not records:
            return []
        texts = [str(record["text"]) for record in records]
        frame = pd.concat([self._frame(text) for text in texts], ignore_index=True)
        probabilities = self.model.predict_proba(frame)[:, 1]
        top_drivers = self.feature_importance[:5]
        output = []
        for text, probability in zip(texts, probabilities, strict=True):
            probability = float(probability)
            label = int(probability >= self.threshold)
            output.append(
                {
                    "label": label,
                    "prediction": self.class_names[label],
                    "probability": round(probability, 4),
                    "risk_band": risk_band(probability),
                    "confidence": round(max(probability, 1.0 - probability), 4),
                    "profile_flags": profile_flags(text),
                    "text_stats": compute_text_stats(text),
                    "top_drivers": top_drivers,
                    "top_tokens": token_cues(self.model, text, top_n=8),
                }
            )
        return output

    def predict_record(self, record: dict) -> dict:
        return self.predict_records([record])[0]

    def info(self) -> dict:
        return {
            "best_model": self.best_model,
            "threshold": self.threshold,
            "metrics": self.metrics,
            "group_importance": self.groups,
            "feature_importance": self.feature_importance,
            "examples": self.examples,
            "class_names": {str(key): value for key, value in self.class_names.items()},
            "trained_at": self.trained_at,
        }


def load_predictor(path: str | Path = MODEL_PATH) -> ModerationPredictor:
    return ModerationPredictor.from_file(path)
