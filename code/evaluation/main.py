from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import SAMPLE_INPUT  # noqa: E402
from main import process_file  # noqa: E402

COMPARE_FIELDS = [
    "evidence_standard_met",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def _normalize(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().lower()


def _flag_set(value: object) -> set[str]:
    text = _normalize(value)
    if not text or text == "none":
        return set()
    return {part.strip() for part in text.split(";") if part.strip() and part.strip() != "none"}


def score_predictions(expected: pd.DataFrame, predicted: pd.DataFrame) -> dict:
    merged = expected.merge(
        predicted,
        on=["user_id", "image_paths", "user_claim", "claim_object"],
        suffixes=("_expected", "_pred"),
        how="inner",
    )
    field_scores = {}
    exact_rows = 0
    for _, row in merged.iterrows():
        row_exact = True
        for field in COMPARE_FIELDS:
            exp = row.get(f"{field}_expected", row.get(field))
            pred = row.get(f"{field}_pred")
            if field == "risk_flags":
                exp_set = _flag_set(exp)
                pred_set = _flag_set(pred)
                match = exp_set == pred_set
            else:
                match = _normalize(exp) == _normalize(pred)
            field_scores.setdefault(field, []).append(match)
            row_exact = row_exact and match
        exact_rows += int(row_exact)

    metrics = {
        "rows_compared": len(merged),
        "exact_row_match_rate": exact_rows / max(1, len(merged)),
        "field_accuracy": {field: sum(vals) / len(vals) for field, vals in field_scores.items()},
    }
    return metrics


def evaluate(input_path: Path, output_dir: Path) -> dict:
    expected = pd.read_csv(input_path)
    expected_inputs = expected[["user_id", "image_paths", "user_claim", "claim_object"]]

    results = {}
    for strategy in ("heuristic", "auto"):
        pred_path = output_dir / f"sample_predictions_{strategy}.csv"
        process_file(input_path, pred_path, strategy=strategy)
        predicted = pd.read_csv(pred_path)
        metrics = score_predictions(expected, predicted)
        results[strategy] = metrics

    report_path = output_dir / "evaluation_metrics.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate claim review strategies on sample data")
    parser.add_argument("--input", type=Path, default=SAMPLE_INPUT)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Sample input not found: {args.input}", file=sys.stderr)
        return 1

    results = evaluate(args.input, args.output_dir)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
