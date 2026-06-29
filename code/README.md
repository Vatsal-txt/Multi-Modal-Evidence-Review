# Multi-Modal Evidence Review Agent

Python solution for the HackerRank Orchestrate June 2026 challenge. The agent verifies damage claims for **cars**, **laptops**, and **packages** using submitted images, claim conversations, user history, and evidence requirements.

## Architecture

```
Claim CSV row
    │
    ├─ claim_parser.py      → extract issue type, object part, prompt-injection signals
    ├─ image_quality.py     → blur, brightness, edge density, text-like overlays
    ├─ data_loader.py       → user history + evidence requirements
    └─ vision_analyzer.py     → Claude vision (primary) or heuristic fallback
           │
           └─ review_agent.py → normalize outputs to required schema
```

## Strategies

| Strategy | Description |
|---|---|
| `auto` | Uses Claude vision when `ANTHROPIC_API_KEY` is set; otherwise heuristic CV + rules |
| `vlm` | Requires Claude vision API |
| `heuristic` | Offline CV + rule-based baseline for evaluation comparison |

## Setup

```bash
cd code
pip install -r requirements.txt
```

Optional environment variables (`.env` supported):

```bash
ANTHROPIC_API_KEY=your_key_here
VLM_MODEL=claude-sonnet-4-20250514
REVIEW_STRATEGY=auto
```

## Run

Generate predictions for the test set:

```bash
python main.py
```

Custom paths:

```bash
python main.py --input ../dataset/claims.csv --output ../dataset/output.csv --strategy auto
```

Evaluate on labeled sample data:

```bash
python evaluation/main.py
```

## Output

Writes `dataset/output.csv` with the required 14 columns in the exact order specified in `problem_statement.md`.

## Design notes

- Images are treated as the primary source of truth.
- Prompt-injection phrases in conversations or image overlays are flagged and never used as approval evidence.
- User history contributes risk flags but does not override clear visual evidence.
- The heuristic fallback keeps the pipeline runnable offline for development and baseline comparison.
