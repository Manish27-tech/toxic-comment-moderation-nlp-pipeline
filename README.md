# Toxic Comment Moderation NLP Pipeline

An end-to-end, CPU-friendly NLP pipeline for **binary toxic-comment triage**. It covers deterministic data generation, text and style feature engineering, four classical classifiers, stratified cross-validation, holdout evaluation, permutation importance, token-level evidence, a FastAPI service, a browser interface, tests, CI and documentation.

The project extends my public portfolio with a moderation-focused NLP task: instead of sorting topics, sentiment, support intents or phishing mail, it decides whether a comment is **civil** or **toxic** and explains the decision. Everything runs offline against a committed synthetic dataset, so results are reproducible in seconds.

> **Synthetic benchmark.** All comments are generated from templates and labeled with controlled noise. Reported scores validate the pipeline mechanics; they are **not** evidence of real-world moderation quality and must not be used to police real communities without retraining and human review.

## Highlights

- Binary text classification: `civil` vs `toxic`
- Word TF-IDF (1–2 grams), character TF-IDF (3–5 grams) and seven style signals
- Logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes
- 3-fold stratified cross-validation with PR AUC / ROC AUC / macro F1 tracking
- Permutation importance at feature and feature-group level
- Token-level evidence for each verdict
- Risk bands (`low`, `moderate`, `high`, `critical`) plus moderation flags
- FastAPI JSON API, batch endpoint and a dependency-free browser UI
- Deterministic synthetic data, reproducible training, pytest suite and GitHub Actions CI
- MIT licensed

## Results (synthetic holdout, 800 comments)

Best model selected by cross-validated ROC AUC: **logistic regression**.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9650 |
| Balanced accuracy | 0.9625 |
| Precision (toxic) | 0.9696 |
| Recall (toxic) | 0.9466 |
| F1 (toxic) | 0.9580 |
| Macro F1 | 0.9640 |
| ROC AUC | 0.9581 |
| PR AUC | 0.9445 |
| Log loss | 0.1665 |
| False positive rate | 0.0216 |
| False negative rate | 0.0534 |

Confusion matrix (rows observed, columns predicted):

| | civil | toxic |
| --- | ---: | ---: |
| **civil** | 453 | 10 |
| **toxic** | 18 | 319 |

Cross-validation (3 folds, mean scores):

| Model | Accuracy | ROC AUC | PR AUC |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.9613 | 0.9615 | 0.9425 |
| Linear SVM (calibrated) | 0.9613 | 0.9610 | 0.9399 |
| SGD log-loss | 0.9394 | 0.9592 | 0.9385 |
| Multinomial NB | 0.9613 | 0.9611 | 0.9469 |

Permutation importance attributes roughly **95%** of the signal to lexical content (`text`), with `second_person` and `caps_ratio` the strongest style cues. That is expected for a template-generated corpus and is reported honestly rather than dressed up as linguistic insight.

### Figures

| Confusion matrix | ROC curve |
| --- | --- |
| ![Confusion matrix](reports/confusion_matrix.png) | ![ROC curve](reports/roc_curve.png) |

| Per-class quality | Model comparison |
| --- | --- |
| ![Per-class metrics](reports/class_metrics.png) | ![CV comparison](reports/cv_comparison.png) |

| Signal groups |
| --- |
| ![Group importance](reports/group_importance.png) |

## Dataset

`data/comments.csv` is rebuilt deterministically with:

```bash
python scripts/build_dataset.py
```

- 4,000 comments: 3,200 train / 800 test
- About 42% toxic, with 4% label noise to avoid a perfectly separable corpus
- 18 civil and 20 toxic templates over 14 discussion topics
- Style variation: casing, exclamation marks, second-person address, links, emoji
- Committed CSV plus generator so the dataset can be audited and regenerated

Columns: `comment_id`, `text`, `comment_length`, `word_count`, `caps_ratio`, `exclamation_count`, `second_person`, `url_count`, `emoji_count`, `toxic`, `split`.

The train/test split is fixed in the CSV. Cross-validation is run only on the training split; the holdout split is touched once for final metrics.

## Pipeline

1. **Generate** a deterministic synthetic comment stream (`src/generator.py`).
2. **Validate** schema, binary target, split integrity and non-empty text (`src/data.py`).
3. **Preprocess** text with word and character TF-IDF; median-impute and standardize style features (`src/features.py`).
4. **Compare** four classifiers with 3-fold stratified cross-validation, scoring accuracy, balanced accuracy, toxic F1, macro F1, ROC AUC and PR AUC (`src/models.py`).
5. **Select** the best model by mean cross-validated ROC AUC and refit on the full training split.
6. **Evaluate** once on the holdout split with a fixed 0.5 threshold and write metrics, confusion matrix, ROC curve and comparisons (`src/evaluate.py`).
7. **Explain** with permutation importance, feature-group shares, moderation flags and token evidence (`src/explain.py`).
8. **Serve** through FastAPI and the browser UI (`src/api.py`, `web/`).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the app:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>. The repository also includes committed `artifacts/model.joblib` and `artifacts/metadata.json`, so the API can start without retraining.

Score a bundled example from the CLI:

```bash
python scripts/predict_example.py
python scripts/predict_example.py --file examples/civil_comment.json
python -m src predict --text "Thanks for the detailed migration notes."
python -m src info
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and model name |
| `GET` | `/api/classes` | Class names and decision threshold |
| `GET` | `/api/examples` | Reference comments from the holdout set |
| `GET` | `/api/model` | Metadata, metrics, importances and examples |
| `POST` | `/api/predict` | Score one comment |
| `POST` | `/api/predict/batch` | Score 1–32 comments |
| `GET` | `/` | Browser interface |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"You are a pathetic idiot and your roadmap take is complete garbage. Shut up and delete your account!!!"}'
```

Response (abridged):

```json
{
  "label": 1,
  "prediction": "toxic",
  "probability": 0.9602,
  "risk_band": "critical",
  "confidence": 0.9602,
  "profile_flags": ["profanity: garbage, idiot, pathetic", "multiple exclamation marks", "second-person address"],
  "text_stats": {"comment_length": 102, "word_count": 18, "caps_ratio": 0.0247, "exclamation_count": 3, "second_person": 1, "url_count": 0, "emoji_count": 0},
  "top_drivers": [{"feature": "text", "group": "lexical", "importance": 0.223}],
  "top_tokens": [{"token": "delete", "weight": 0.0912}, {"token": "idiot", "weight": 0.0818}]
}
```

The live model returns the full driver and token lists.

## Project Structure

```text
.
├── .github/workflows/ci.yml    # lint, dataset rebuild, tests, train, readiness
├── artifacts/                  # committed model.joblib + metadata.json
├── data/comments.csv           # committed synthetic dataset
├── docs/                       # architecture, model card, API notes
├── examples/                   # civil and toxic JSON payloads
├── reports/                    # metrics and generated figures
├── scripts/                    # dataset build, readiness, example scoring
├── src/                        # config, data, features, models, train, predict, API
├── tests/                      # pytest suite
├── web/                        # browser interface
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Docker

```bash
docker build -t toxic-comment-moderation .
docker run --rm -p 8000:8000 toxic-comment-moderation
```

The image rebuilds the dataset, trains the reference pipeline, then serves the API with a health check.

## Engineering Notes

- **Determinism:** fixed generator seed, fixed split and fixed `random_state` for CV, models and permutation importance.
- **Leakage control:** vectorizers and scalers are fit inside each CV fold through the scikit-learn pipeline.
- **Model selection:** cross-validated ROC AUC, not holdout accuracy, so the test split stays untouched until the end.
- **Serialization:** one joblib payload contains the model, threshold, metrics, importances and UI examples.
- **Tests:** cover configuration, generator determinism, schema validation, text features, model registry, metrics, explanations, inference, API contracts and the full training orchestration.
- **Lint and CI:** ruff (`E`, `F`, `I`, `B`) and GitHub Actions on Python 3.11.
- **No network dependency:** the pipeline downloads nothing; training completes in about a minute on CPU.

## Limitations

- Synthetic templates are repetitive; real comment threads are far more varied, multilingual and context-dependent.
- Toxicity is context-sensitive: reclaimed language, quotations, news reporting and satire can look toxic in isolation.
- The 0.5 threshold is a benchmark default, not a policy choice. Real deployments need per-community thresholds and appeals.
- Style features such as caps ratio and second-person address can encode dialect and writing-style bias.
- The model has no notion of thread context, author history, targets or severity; a single comment is scored in isolation.
- No demographic fairness audit is possible on synthetic templates. Real use requires disaggregated evaluation.

## Ethical Use

Automated moderation should **assist**, not replace, human reviewers. This project is a portfolio benchmark: do not deploy it to silence people, and do not treat a probability as a verdict. If adapted to real data, add annotation guidelines, adjudication, appeal paths, bias testing, privacy review and rate limits.

## License

MIT. See [LICENSE](LICENSE).
