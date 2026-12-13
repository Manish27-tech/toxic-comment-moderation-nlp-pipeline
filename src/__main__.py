"""Command line entry point for comment moderation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import METADATA_PATH, MODEL_PATH
from .predict import load_predictor
from .utils import load_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Toxic-comment moderation utilities",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="show trained model metadata")
    info.add_argument("--model", default=str(MODEL_PATH))
    info.add_argument("--metadata", default=str(METADATA_PATH))

    predict = subparsers.add_parser("predict", help="score one comment")
    predict.add_argument("--text", help="comment text")
    predict.add_argument("--file", help="read a JSON file containing text")
    predict.add_argument("--model", default=str(MODEL_PATH))

    serve = subparsers.add_parser("serve", help="start the FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    return parser


def _info(args: argparse.Namespace) -> int:
    metadata_path = Path(args.metadata)
    if metadata_path.exists():
        print(json.dumps(load_json(metadata_path), indent=2))
        return 0
    print(json.dumps(load_predictor(args.model).info(), indent=2))
    return 0


def _predict(args: argparse.Namespace) -> int:
    if args.file:
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
    elif args.text:
        payload = {"text": args.text}
    else:
        raise ValueError("provide --text or --file")
    print(json.dumps(load_predictor(args.model).predict_record(payload), indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {"info": _info, "predict": _predict, "serve": _serve}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
