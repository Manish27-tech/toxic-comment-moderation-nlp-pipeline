"""Score a bundled comment with the trained artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODEL_PATH
from src.predict import load_predictor

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a bundled comment")
    parser.add_argument(
        "--file",
        default=str(EXAMPLES_DIR / "toxic_comment.json"),
        help="comment JSON payload",
    )
    parser.add_argument("--model", default=str(MODEL_PATH))
    args = parser.parse_args()

    profile_path = Path(args.file)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    predictor = load_predictor(args.model)
    prediction = predictor.predict_record(profile)

    print(f"comment: {profile_path.name}")
    print(f"model:   {predictor.best_model}")
    print(json.dumps(prediction, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
