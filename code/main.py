from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from config import DEFAULT_INPUT, DEFAULT_OUTPUT, SAMPLE_INPUT, STRATEGY
from data_loader import load_claims, write_output
from review_agent import EvidenceReviewAgent

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
LOGGER = logging.getLogger("main")


def process_file(input_path: Path, output_path: Path, strategy: str) -> pd.DataFrame:
    df = load_claims(input_path, input_only=True)
    agent = EvidenceReviewAgent(strategy=strategy)
    records = []
    total = len(df)
    for idx, row in df.iterrows():
        LOGGER.info("Processing claim %d/%d for user %s", idx + 1, total, row["user_id"])
        try:
            records.append(agent.process_row(row.to_dict()))
        except Exception as exc:
            LOGGER.exception("Failed on row %d: %s", idx, exc)
            records.append(
                {
                    "user_id": row["user_id"],
                    "image_paths": row["image_paths"],
                    "user_claim": row["user_claim"],
                    "claim_object": row["claim_object"],
                    "evidence_standard_met": "false",
                    "evidence_standard_met_reason": "Processing error prevented automated review.",
                    "risk_flags": "manual_review_required",
                    "issue_type": "unknown",
                    "object_part": "unknown",
                    "claim_status": "not_enough_information",
                    "claim_status_justification": f"The claim could not be processed safely: {exc}",
                    "supporting_image_ids": "none",
                    "valid_image": "false",
                    "severity": "unknown",
                }
            )
    output_df = pd.DataFrame(records)
    write_output(output_df, output_path)
    LOGGER.info("Wrote %d rows to %s", len(output_df), output_path)
    return output_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-modal damage claim evidence reviewer")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input claims CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output predictions CSV")
    parser.add_argument(
        "--strategy",
        choices=["auto", "vlm", "heuristic"],
        default=STRATEGY,
        help="Review strategy: auto (VLM if key present), vlm, or heuristic",
    )
    args = parser.parse_args(argv)

    if not args.input.exists():
        LOGGER.error("Input file not found: %s", args.input)
        return 1

    process_file(args.input, args.output, args.strategy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
