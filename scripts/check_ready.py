"""Check dataset, preprocessing and optional model artifact."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH, FEATURE_NAMES, MODEL_PATH
from src.data import dataset_summary, load_dataset, split_features_target
from src.features import build_preprocessor
from src.predict import load_predictor


def main() -> int:
    failures: list[str] = []

    if DATASET_PATH.exists():
        data = load_dataset(DATASET_PATH)
        summary = dataset_summary(data)
        if summary["train_rows"] != 3_200 or summary["test_rows"] != 800:
            failures.append(f"unexpected split sizes: {summary['train_rows']}/{summary['test_rows']}")
        else:
            print(f"[ok] dataset {DATASET_PATH.name}: 3200 train / 800 test comments")
    else:
        failures.append(f"missing dataset: {DATASET_PATH}")

    if not failures:
        features, target = split_features_target(data["train"])
        matrix = build_preprocessor().fit_transform(features)
        if matrix.shape[0] != 3_200 or matrix.shape[1] < len(FEATURE_NAMES):
            failures.append(f"unexpected preprocessed matrix: {matrix.shape}")
        else:
            print(f"[ok] preprocessing: {matrix.shape[1]} encoded columns for {len(FEATURE_NAMES)} inputs")
        if set(target.unique()) != {0, 1}:
            failures.append("target is not binary")

    if MODEL_PATH.exists():
        predictor = load_predictor(MODEL_PATH)
        print(f"[ok] model artifact: {predictor.best_model}")
    else:
        print("[skip] model artifact not found; run `python -m src.train`")

    if failures:
        for failure in failures:
            print(f"[fail] {failure}")
        return 1
    print("[ok] pipeline is ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
