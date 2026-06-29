from __future__ import annotations

from typing import Dict, List

from claim_parser import parse_claim
from config import CAR_PARTS, LAPTOP_PARTS, PACKAGE_PARTS, VALID_ISSUE_TYPES, VALID_RISK_FLAGS, VALID_SEVERITY
from data_loader import load_evidence_requirements, load_user_history, parse_image_paths
from image_quality import analyze_images
from vision_analyzer import VisionAnalyzer


class EvidenceReviewAgent:
    def __init__(self, strategy: str = "auto") -> None:
        use_vlm = strategy in {"auto", "vlm"}
        self.analyzer = VisionAnalyzer(use_vlm=use_vlm and strategy != "heuristic")
        self.user_history = load_user_history()
        self.evidence_requirements = load_evidence_requirements()

    def process_row(self, row: dict) -> dict:
        user_id = str(row["user_id"])
        image_paths = str(row["image_paths"])
        user_claim = str(row["user_claim"])
        claim_object = str(row["claim_object"]).strip().lower()

        parsed = parse_claim(user_claim, claim_object)
        images = parse_image_paths(image_paths)
        metrics = analyze_images(images)
        history = self.user_history.get(user_id, {})

        result = self.analyzer.analyze(claim_object, user_claim, parsed, metrics, history)
        normalized = self._normalize_result(result, claim_object)

        return {
            "user_id": user_id,
            "image_paths": image_paths,
            "user_claim": user_claim,
            "claim_object": claim_object,
            **normalized,
        }

    def _normalize_result(self, result: dict, claim_object: str) -> dict:
        allowed_parts = {
            "car": CAR_PARTS,
            "laptop": LAPTOP_PARTS,
            "package": PACKAGE_PARTS,
        }.get(claim_object, {"unknown"})

        issue_type = str(result.get("issue_type", "unknown"))
        if issue_type not in VALID_ISSUE_TYPES:
            issue_type = "unknown"

        object_part = str(result.get("object_part", "unknown"))
        if object_part not in allowed_parts:
            object_part = "unknown"

        severity = str(result.get("severity", "unknown"))
        if severity not in VALID_SEVERITY:
            severity = "unknown"

        risk_flags = self._normalize_flags(result.get("risk_flags", ["none"]))
        supporting = result.get("supporting_image_ids", ["none"])
        if isinstance(supporting, str):
            supporting = [s.strip() for s in supporting.split(";") if s.strip()]
        if not supporting:
            supporting = ["none"]

        evidence_met = result.get("evidence_standard_met", False)
        if isinstance(evidence_met, str):
            evidence_met = evidence_met.strip().lower() == "true"

        valid_image = result.get("valid_image", False)
        if isinstance(valid_image, str):
            valid_image = valid_image.strip().lower() == "true"

        claim_status = str(result.get("claim_status", "not_enough_information"))
        if claim_status not in {"supported", "contradicted", "not_enough_information"}:
            claim_status = "not_enough_information"

        return {
            "evidence_standard_met": "true" if evidence_met else "false",
            "evidence_standard_met_reason": str(result.get("evidence_standard_met_reason", "")).strip(),
            "risk_flags": ";".join(risk_flags),
            "issue_type": issue_type,
            "object_part": object_part,
            "claim_status": claim_status,
            "claim_status_justification": str(result.get("claim_status_justification", "")).strip(),
            "supporting_image_ids": ";".join(supporting),
            "valid_image": "true" if valid_image else "false",
            "severity": severity,
        }

    @staticmethod
    def _normalize_flags(raw) -> List[str]:
        if isinstance(raw, list):
            flags = [str(f).strip() for f in raw if str(f).strip()]
        else:
            flags = [f.strip() for f in str(raw).split(";") if f.strip()]
        cleaned = [f for f in flags if f in VALID_RISK_FLAGS and f != "none"]
        return cleaned or ["none"]
