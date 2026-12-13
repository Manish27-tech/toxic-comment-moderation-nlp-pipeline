# API Guide

Base URL: `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`.

## Health

```http
GET /api/health
```

```json
{"status": "ok", "model": "logistic_regression"}
```

Returns `503` when the service started without a trained artifact.

## Classes

```http
GET /api/classes
```

```json
{"classes": {"0": "civil", "1": "toxic"}, "threshold": 0.5}
```

## Model metadata

```http
GET /api/model
```

Returns the selected model, threshold, holdout metrics, class names, group and feature importance, reference examples and training timestamp.

## Examples

```http
GET /api/examples
```

Returns up to four holdout comments with their observed label, predicted verdict, probability, risk band, flags and token cues.

## Predict one comment

```http
POST /api/predict
Content-Type: application/json
```

```json
{"text": "Thanks for the detailed migration write-up. The examples made the trade-offs clear; could you share the benchmark source?"}
```

Validation: `text` is required, 1–2,000 characters.

Response fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `label` | integer | 0 = civil, 1 = toxic |
| `prediction` | string | class name |
| `probability` | float | P(toxic) |
| `risk_band` | string | low / moderate / high / critical |
| `confidence` | float | max(p, 1 − p) |
| `profile_flags` | string[] | rule-based moderation flags |
| `text_stats` | object | length, words, caps ratio, exclamations, second person, links, emoji |
| `top_drivers` | object[] | strongest global features |
| `top_tokens` | object[] | weighted token evidence for this comment |

Example:

```json
{
  "label": 0,
  "prediction": "civil",
  "probability": 0.0684,
  "risk_band": "low",
  "confidence": 0.9316,
  "profile_flags": ["second-person address"],
  "text_stats": {
    "comment_length": 121,
    "word_count": 20,
    "caps_ratio": 0.0202,
    "exclamation_count": 0,
    "second_person": 1,
    "url_count": 0,
    "emoji_count": 0
  },
  "top_drivers": [{"feature": "text", "group": "lexical", "importance": 0.223}],
  "top_tokens": [{"token": "the benchmark", "weight": -0.1524}, {"token": "could", "weight": -0.1039}]
}
```

## Predict a batch

```http
POST /api/predict/batch
Content-Type: application/json
```

```json
{
  "comments": [
    {"text": "Could you share the benchmark source?"},
    {"text": "Shut up, you clown. This take is worthless."}
  ]
}
```

Accepts 1–32 comments and returns `{"predictions": [...]}` in request order. Ordering is preserved by construction.

## Errors

| Status | Cause |
| --- | --- |
| `422` | Missing/blank text, text over 2,000 characters, empty or oversized batch |
| `503` | Model artifact missing at startup |
| `500` | Unexpected inference failure |

## CLI equivalents

```bash
python -m src info
python -m src predict --text "A calm and useful comment."
python -m src predict --file examples/toxic_comment.json
python -m src serve --port 8000
```

## Client examples

### Python

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/api/predict",
    json={"text": "This is a thoughtful write-up, thanks."},
    timeout=10,
)
response.raise_for_status()
print(response.json()["prediction"], response.json()["probability"])
```

### curl

```bash
curl -s http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Great write-up, the examples helped."}'
```
