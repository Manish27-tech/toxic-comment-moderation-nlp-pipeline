"""FastAPI toxic-comment moderation service."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_PATH, WEB_DIR
from .predict import load_predictor
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CommentFeatures,
    ModelInfoResponse,
    PredictionResponse,
)


def create_app(model_path: str | Path = MODEL_PATH) -> FastAPI:
    app = FastAPI(
        title="Toxic Comment Moderation NLP API",
        description="TF-IDF and style-signal moderation with classical machine learning.",
        version="1.0.0",
    )
    predictor = load_predictor(model_path)
    app.state.predictor = predictor

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": predictor.best_model}

    @app.get("/api/classes")
    def classes() -> dict:
        return {"classes": predictor.class_names, "threshold": predictor.threshold}

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": predictor.examples}

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> dict:
        return predictor.info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(comment: CommentFeatures) -> dict:
        return predictor.predict_record(comment.model_dump())

    @app.post("/api/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(request: BatchPredictionRequest) -> dict:
        records = [comment.model_dump() for comment in request.comments]
        return {"predictions": predictor.predict_records(records)}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


try:
    app = create_app()
except FileNotFoundError as exc:  # pragma: no cover - fresh clone before training
    startup_error = str(exc)
    app = FastAPI(title="Toxic Comment Moderation NLP API (untrained)")
    app.state.startup_error = startup_error

    @app.get("/api/health")
    def missing_model() -> dict:
        raise HTTPException(status_code=503, detail=startup_error)
