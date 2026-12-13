"""Build the committed synthetic comment dataset."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH
from src.generator import build_dataset, label_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic comments")
    parser.add_argument("--output", default=str(DATASET_PATH))
    parser.add_argument("--train-rows", type=int, default=3_200)
    parser.add_argument("--test-rows", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build_dataset(
        train_rows=args.train_rows,
        test_rows=args.test_rows,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} comments to {output}")
    print(f"train labels: {label_counts(rows, 'train')}")
    print(f"test labels: {label_counts(rows, 'test')}")


if __name__ == "__main__":
    main()
