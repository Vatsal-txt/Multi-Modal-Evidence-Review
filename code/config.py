from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_INPUT = DATASET_DIR / "claims.csv"
DEFAULT_OUTPUT = DATASET_DIR / "output.csv"
SAMPLE_INPUT = DATASET_DIR / "sample_claims.csv"

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
VLM_MODEL = os.environ.get("VLM_MODEL", "claude-sonnet-4-20250514")
VLM_MAX_TOKENS = int(os.environ.get("VLM_MAX_TOKENS", "1024"))
STRATEGY = os.environ.get("REVIEW_STRATEGY", "auto")

OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

VALID_CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}
VALID_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
}
VALID_SEVERITY = {"none", "low", "medium", "high", "unknown"}
VALID_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
}

CAR_PARTS = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
    "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
}
LAPTOP_PARTS = {
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown",
}
PACKAGE_PARTS = {
    "box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown",
}
