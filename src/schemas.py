"""Request and response contracts for the moderation API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CommentFeatures(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)


class BatchPredictionRequest(BaseModel):
    comments: list[CommentFeatures] = Field(min_length=1, max_length=32)


class DriverItem(BaseModel):
    feature: str
    group: str
    importance: float


class TokenCue(BaseModel):
    token: str
    weight: float


class PredictionResponse(BaseModel):
    label: int
    prediction: str
    probability: float
    risk_band: str
    confidence: float
    profile_flags: list[str]
    text_stats: dict
    top_drivers: list[DriverItem]
    top_tokens: list[TokenCue]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    best_model: str
    threshold: float
    metrics: dict
    group_importance: list[dict]
    feature_importance: list[dict]
    examples: list[dict]
    class_names: dict[str, str]
    trained_at: str
