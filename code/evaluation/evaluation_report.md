# Evaluation Report

## Strategies compared

| Strategy | Description |
|---|---|
| **Heuristic** | Offline CV metrics (blur, brightness, edge density) + conversation parsing + user-history risk flags |
| **Auto (VLM)** | Claude vision when `ANTHROPIC_API_KEY` is configured; otherwise same heuristic fallback |

Run evaluation:

```bash
cd code
python evaluation/main.py
```

Metrics are written to `code/evaluation/evaluation_metrics.json`.

## Final strategy for test predictions

**`auto`** is used for `dataset/output.csv`. When an Anthropic API key is available, Claude vision inspects each image set with a structured JSON prompt. Without a key, the heuristic pipeline still produces schema-valid predictions.

## Operational analysis (approximate)

Assumptions for full test set (`claims.csv`, 44 rows, ~111 images):

| Metric | Heuristic | VLM (Claude Sonnet) |
|---|---|---|
| Model calls | 0 | ~44 (1 per claim, multi-image) |
| Input tokens | 0 | ~2,500–4,000 per claim (prompt + images) |
| Output tokens | 0 | ~200–350 per claim |
| Images processed | 111 | 111 |
| Est. cost | $0 | ~$0.80–$1.50 (image + text pricing) |
| Runtime | ~30–60 s | ~3–8 min (sequential, no batching) |

### TPM / RPM considerations

- Claims are processed sequentially to avoid rate-limit bursts.
- Images for a single claim are bundled into one VLM request rather than one call per image.
- Heuristic mode supports fast local iteration without API spend.
- Retries are not automatic; failed VLM calls fall back to heuristics.

### Recommended production improvements

- Cache VLM responses keyed by `(user_id, image_paths hash)`.
- Batch low-risk package claims separately from multi-part car claims.
- Add explicit retry with exponential backoff for 429 responses.
- Pre-filter unusable images with the CV quality gate before calling the VLM.
