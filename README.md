# Multi-Modal Evidence Review

A system that verifies damage claims using images, a short claim conversation, user history, and minimum evidence requirements.

Each claim is about one of three object types: **car**, **laptop**, or **package**.

The system decides whether submitted images **support** the user's claim, **contradict** it, or **do not provide enough information**.

Images are the primary source of truth. The user conversation defines what needs to be checked. User history can add risk context, but should not override clear visual evidence by itself.

---

## Problem Statement

For each claim, the system:

- extracts the actual damage claim from the conversation
- inspects one or more submitted images
- decides whether the image evidence is sufficient
- identifies the visible issue type
- identifies the relevant object part
- decides whether the claim is supported, contradicted, or lacks enough information
- selects the image IDs that support the decision
- flags image quality, mismatch, authenticity, or user-history risks
- estimates severity
- produces short justifications grounded in the images

### Input

Each row in `dataset/claims.csv` contains:

| Column | Description |
|---|---|
| `user_id` | User submitting the claim (lookup in `dataset/user_history.csv`) |
| `image_paths` | One or more image paths, separated by semicolons |
| `user_claim` | Chat transcript describing the issue |
| `claim_object` | `car`, `laptop`, or `package` |

### Output

The system writes one row per claim to `dataset/output.csv` with:

| Column | Description |
|---|---|
| `evidence_standard_met` | Whether the image set is sufficient to evaluate the claim |
| `evidence_standard_met_reason` | Short reason for the evidence decision |
| `risk_flags` | Semicolon-separated risk flags, or `none` |
| `issue_type` | Visible issue type |
| `object_part` | Relevant object part |
| `claim_status` | `supported`, `contradicted`, or `not_enough_information` |
| `claim_status_justification` | Concise explanation grounded in image evidence |
| `supporting_image_ids` | Image IDs supporting the decision, or `none` |
| `valid_image` | Whether the image set is usable for automated review |
| `severity` | `none`, `low`, `medium`, `high`, or `unknown` |

See [`problem_statement.md`](./problem_statement.md) for the full schema and allowed values.

---

## File Structure

```text
.
├── README.md
├── problem_statement.md
├── code/
│   ├── main.py                  # Entry point — processes claims and writes output.csv
│   ├── config.py                # Paths, schema, and environment settings
│   ├── data_loader.py           # CSV loading and image path resolution
│   ├── claim_parser.py          # Extract issue type and object part from conversation
│   ├── image_quality.py         # Blur, brightness, and image quality checks
│   ├── vision_analyzer.py       # Claude vision analysis + heuristic fallback
│   ├── review_agent.py          # Orchestrates the full review pipeline
│   ├── requirements.txt
│   ├── .env.example
│   └── evaluation/
│       ├── main.py              # Strategy comparison on sample claims
│       └── evaluation_report.md
└── dataset/
    ├── claims.csv               # Test inputs
    ├── sample_claims.csv        # Labeled examples for development
    ├── user_history.csv         # Historical claim counts and risk context
    ├── evidence_requirements.csv
    ├── output.csv               # Generated predictions
    └── images/
        ├── sample/              # Images for sample_claims.csv
        └── test/                # Images for claims.csv
```

---

## How to Run

### 1. Install dependencies

```bash
cd code
pip install -r requirements.txt
```

### 2. Configure environment (optional)

For Claude vision-powered review, copy the example env file and add your API key:

```bash
cp .env.example .env
```

Set in `.env`:

```bash
ANTHROPIC_API_KEY=your_key_here
REVIEW_STRATEGY=auto
```

### 3. Generate predictions

Process all test claims and write `dataset/output.csv`:

```bash
python main.py
```

Custom input/output paths:

```bash
python main.py --input ../dataset/claims.csv --output ../dataset/output.csv
```

### 4. Choose a strategy

| Strategy | Description |
|---|---|
| `auto` | Uses Claude vision when an API key is set; otherwise falls back to heuristics |
| `vlm` | Requires `ANTHROPIC_API_KEY` — sends images to Claude for analysis |
| `heuristic` | Offline mode — CV metrics and rule-based parsing, no API needed |

```bash
python main.py --strategy heuristic
python main.py --strategy auto
```

---

## Architecture

```
Claim row (CSV)
    │
    ├─ claim_parser.py      → extract issue type, object part, risk signals
    ├─ image_quality.py     → blur, brightness, edge density checks
    ├─ data_loader.py       → user history + evidence requirements
    └─ vision_analyzer.py   → Claude vision (primary) or heuristic fallback
           │
           └─ review_agent.py → normalize and write structured output
```
