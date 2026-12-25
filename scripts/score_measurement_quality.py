"""Write a review table for all detections without changing the original run."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.detection.measurement_quality import MeasurementQuality, load_run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, parents = load_run(args.run_dir)
    model = MeasurementQuality(args.model, parents)
    review = model.review(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(args.out, index=False, mode="x")
    print(f"Review recommended for {review['review_recommended'].sum()} of {len(review)} detections")


if __name__ == "__main__":
    main()
