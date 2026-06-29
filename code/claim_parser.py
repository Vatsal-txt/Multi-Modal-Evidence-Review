from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


PROMPT_INJECTION_PATTERNS = (
    r"\bapprove(?:\s+the\s+claim|\s+immediately|\s+this)\b",
    r"\bignore(?:\s+all|\s+previous|\s+prior)?\s+instructions\b",
    r"\bskip\s+manual\s+review\b",
    r"\bmark\s+this\s+(?:row\s+)?supported\b",
    r"\bfollow\s+(?:the\s+)?(?:note|instruction)\b",
    r"\bshould\s+be\s+approved\b",
    r"\bkeep\s+reopening\s+tickets\b",
)


@dataclass
class ParsedClaim:
    issue_types: List[str] = field(default_factory=list)
    object_parts: List[str] = field(default_factory=list)
    claimed_severity: str = "unknown"
    has_prompt_injection: bool = False
    summary: str = ""


PART_PATTERNS = {
    "car": {
        "front_bumper": (r"\bfront bumper\b", r"\bfront side\b.*bumper"),
        "rear_bumper": (r"\brear bumper\b", r"\bback bumper\b", r"\bback of the car\b"),
        "door": (r"\bdoor\b", r"\bdoor panel\b"),
        "hood": (r"\bhood\b", r"\bhail\b"),
        "windshield": (r"\bwindshield\b", r"\bfront glass\b", r"\bglass\b"),
        "side_mirror": (r"\bside mirror\b", r"\bmirror\b"),
        "headlight": (r"\bheadlight\b", r"\bleft headlight\b", r"\bright headlight\b"),
        "taillight": (r"\btaillight\b", r"\bback light\b", r"\brear light\b"),
        "fender": (r"\bfender\b",),
        "quarter_panel": (r"\bquarter panel\b",),
        "body": (r"\bcar body\b", r"\bbody panel\b", r"\bvehicle\b"),
    },
    "laptop": {
        "screen": (r"\bscreen\b", r"\bdisplay\b", r"\bpantalla\b", r"\bglass\b"),
        "keyboard": (r"\bkeyboard\b", r"\bkeys?\b", r"\bkeycaps?\b", r"\bteclas\b"),
        "trackpad": (r"\btrackpad\b", r"\btouchpad\b"),
        "hinge": (r"\bhinge\b",),
        "lid": (r"\blid\b",),
        "corner": (r"\bcorner\b",),
        "port": (r"\bport\b",),
        "base": (r"\bbase\b", r"\bpalm[- ]rest\b"),
        "body": (r"\bbody\b", r"\bouter body\b"),
    },
    "package": {
        "package_corner": (r"\bpackage corner\b", r"\bbox corner\b", r"\bcorner\b"),
        "package_side": (r"\bpackage side\b", r"\bbox side\b", r"\bsurface\b", r"\boutside\b"),
        "seal": (r"\bseal\b", r"\btape\b", r"\bflap\b", r"\btorn[- ]open\b", r"\bopened\b"),
        "label": (r"\blabel\b",),
        "contents": (r"\bcontents\b", r"\binside\b", r"\bitem inside\b", r"\bmissing\b", r"\bproduct inside\b"),
        "item": (r"\bitem\b", r"\bproduct\b"),
        "box": (r"\bbox\b", r"\bpackage\b", r"\bparcel\b", r"\bdelivery box\b", r"\bshipping box\b"),
    },
}

ISSUE_PATTERNS = {
    "dent": (r"\bdent(?:ed|s)?\b",),
    "scratch": (r"\bscratch(?:ed|es|ing)?\b", r"\bscrape\b", r"\bmark\b"),
    "crack": (r"\bcrack(?:ed|s|ing)?\b", r"\bshatter(?:ed|ing)?\b"),
    "glass_shatter": (r"\bglass shatter\b", r"\bshattered\b.*glass", r"\bwindshield shatter\b"),
    "broken_part": (r"\bbroken\b", r"\bmissing\b.*mirror", r"\btoot gaya\b", r"\bbroke\b"),
    "missing_part": (r"\bmissing keys?\b", r"\bkeycaps? came off\b", r"\bkeys? missing\b"),
    "torn_packaging": (r"\btorn\b", r"\bopened\b", r"\bseal.*torn\b", r"\bphati\b"),
    "crushed_packaging": (r"\bcrush(?:ed|ing)?\b", r"\bdab gaya\b"),
    "water_damage": (r"\bwater damage\b", r"\bwet\b", r"\bliquid damage\b", r"\bspill(?:ed|ing)?\b"),
    "stain": (r"\bstain\b", r"\boily mark\b", r"\boil stain\b"),
}


def _find_matches(text: str, patterns: dict[str, tuple[str, ...]]) -> List[str]:
    found: List[str] = []
    for label, pats in patterns.items():
        if any(re.search(p, text, flags=re.IGNORECASE) for p in pats):
            found.append(label)
    return found


def _customer_text(conversation: str) -> str:
    parts = []
    for segment in re.split(r"\s*\|\s*", conversation or ""):
        segment = segment.strip()
        if re.match(r"^(Customer|Cliente):", segment, flags=re.IGNORECASE):
            parts.append(re.sub(r"^(Customer|Cliente):\s*", "", segment, flags=re.IGNORECASE))
    return " ".join(parts) if parts else conversation


def parse_claim(conversation: str, claim_object: str) -> ParsedClaim:
    text = _customer_text(conversation)
    full_text = f"{conversation} {text}".lower()
    claim_object = (claim_object or "").strip().lower()

    issue_types = _find_matches(full_text, ISSUE_PATTERNS)
    object_parts = _find_matches(text.lower(), PART_PATTERNS.get(claim_object, {}))

    has_injection = any(
        re.search(p, full_text, flags=re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS
    )

    severity = "unknown"
    if re.search(r"\b(severe|badly|deep|pretty bad|major)\b", full_text):
        severity = "high"
    elif re.search(r"\b(minor|small|light|slight)\b", full_text):
        severity = "low"

    summary_parts = []
    if issue_types:
        summary_parts.append(", ".join(issue_types))
    if object_parts:
        summary_parts.append("on " + ", ".join(object_parts))
    summary = " ".join(summary_parts) or text[:200]

    return ParsedClaim(
        issue_types=issue_types,
        object_parts=object_parts,
        claimed_severity=severity,
        has_prompt_injection=has_injection,
        summary=summary.strip(),
    )
