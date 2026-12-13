# Architecture

## Flow

```text
scripts/build_dataset.py
        │
        ▼
data/comments.csv ──► src/data.py ──► train / test split
                                         │        │
                                         │        └── holdout (used once)
                                         ▼
                                  src/features.py
                         word TF-IDF + char TF-IDF + style
                                         │
                                         ▼
                                   src/models.py
                    CV over 4 classifiers, select by ROC AUC
                                         │
                                         ▼
                                   src/train.py
              final fit ──► evaluation ──► importance ──► artifacts
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
              joblib payload       JSON reports        PNG figures
                    │
                    ▼
              src/predict.py ──► src/api.py ──► web/
```

## Modules

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Paths, seed, threshold, schema, feature groups, lexicon |
| `src/text.py` | Style statistics and profanity lexicon matching |
| `src/generator.py` | Deterministic synthetic comments and labels |
| `src/data.py` | CSV loading, validation, dataset summaries |
| `src/features.py` | Word/char TF-IDF pipelines and numeric preprocessing |
| `src/models.py` | Candidate estimators, CV scoring, model selection |
| `src/evaluate.py` | Holdout metrics and report figures |
| `src/explain.py` | Permutation importance, flags, risk bands, token cues |
| `src/train.py` | Orchestration, artifact and report export |
| `src/predict.py` | Artifact loading and inference |
| `src/schemas.py` | Pydantic request/response contracts |
| `src/api.py` | FastAPI routes and static UI mount |
| `src/__main__.py` | CLI: `info`, `predict`, `serve` |

## Data contract

Input rows must contain `text`, the seven style features, binary `toxic` and `split ∈ {train, test}`. Loading fails loudly on missing columns, unknown splits, non-binary labels, empty text or missing values. No preprocessing state is learned before the train/test split.

## Feature design

- **Word TF-IDF:** lowercase, unigrams and bigrams, sublinear TF, 6,000 features.
- **Character TF-IDF:** `char_wb`, 3–5 grams, 6,000 features, captures obfuscated spellings and punctuation patterns.
- **Style block:** comment length, word count, caps ratio, exclamation count, second-person address, URL count, emoji count. Median imputation and standardization inside the pipeline.
- **Text-only baseline:** multinomial Naive Bayes uses word TF-IDF only, since its likelihood model expects non-negative counts.

## Model selection

Stratified 3-fold CV on the training split, shared fold assignments, six scoring functions. Selection is by mean ROC AUC because the classes are moderately imbalanced and ranking quality matters for triage. PR AUC, macro F1 and balanced accuracy are reported alongside so a single metric cannot hide a trade-off.

The holdout split is scored once after selection. Metrics, confusion matrix, ROC curve, importances and token evidence come from that single pass.

## Inference contract

`ModerationPredictor` recomputes style statistics from raw text, assembles the model frame, predicts a probability and maps it through the stored threshold. Each response includes class, probability, confidence, risk band, text statistics, moderation flags and weighted token evidence. Token weights come from linear coefficients (SVM coefficients are read from the calibrated estimator; NB uses its log-probability difference).

## Failure behaviour

- Missing artifact: startup returns an app whose `/api/health` responds `503` with a training hint.
- Empty or oversized input: rejected by Pydantic (`422`).
- Batch size outside 1–32: rejected by Pydantic (`422`).
- Unknown model file: `FileNotFoundError` with the expected path.

## Determinism

The generator, split, CV folds, estimators and permutation importance all use seed `42`. Rebuilding the dataset and retraining reproduces the committed metrics on the same scikit-learn major version. CI retrains from scratch to catch drift.
