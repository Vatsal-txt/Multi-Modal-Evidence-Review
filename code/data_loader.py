from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from config import DATASET_DIR, OUTPUT_COLUMNS


def resolve_image_path(image_path: str, repo_root: Path | None = None) -> Path:
    root = repo_root or DATASET_DIR.parent
    normalized = image_path.strip().replace("\\", "/")
    candidate = root / "dataset" / normalized
    if candidate.exists():
        return candidate
    alt = root / normalized
    if alt.exists():
        return alt
    return candidate


def parse_image_paths(image_paths: str, repo_root: Path | None = None) -> List[Tuple[str, Path]]:
    entries: List[Tuple[str, Path]] = []
    for raw in (image_paths or "").split(";"):
        raw = raw.strip()
        if not raw:
            continue
        path = resolve_image_path(raw, repo_root)
        image_id = Path(raw).stem
        entries.append((image_id, path))
    return entries


def load_user_history(path: Path | None = None) -> Dict[str, dict]:
    csv_path = path or DATASET_DIR / "user_history.csv"
    df = pd.read_csv(csv_path)
    history: Dict[str, dict] = {}
    for _, row in df.iterrows():
        history[str(row["user_id"])] = row.to_dict()
    return history


def load_evidence_requirements(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or DATASET_DIR / "evidence_requirements.csv"
    return pd.read_csv(csv_path)


def load_claims(path: Path, input_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if input_only:
        input_cols = ["user_id", "image_paths", "user_claim", "claim_object"]
        return df[[c for c in input_cols if c in df.columns]].copy()
    return df.copy()


def write_output(df: pd.DataFrame, path: Path) -> None:
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[OUTPUT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, quoting=1)
