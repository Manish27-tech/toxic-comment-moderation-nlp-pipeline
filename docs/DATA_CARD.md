# Data Card — Synthetic Comment Corpus

## Summary

`data/comments.csv` is a deterministic, synthetic corpus of 4,000 English discussion comments built for binary toxicity triage experiments. It contains no real users, no scraped content and no personal data.

## Generation

```bash
python scripts/build_dataset.py --train-rows 3200 --test-rows 800 --seed 42
```

The generator in `src/generator.py` combines:

- 14 discussion topics (`release`, `roadmap`, `pricing`, `migration`, `API`, `tutorial`, `benchmark`, `design`, `policy`, `update`, `onboarding`, `billing`, `latency`, `docs`)
- 18 civil templates: thanks, disagreement, questions, experience reports, requests
- 20 toxic templates: insults, dismissals, profanity, hostile commands
- Suffixes, optional uppercase, extra exclamation marks, links and emoji
- A toxic base rate near 42%
- 4% label noise so the corpus is not perfectly separable

Rows are shuffled with a fixed seed, then split 3,200 / 800. The split is stored in the CSV and must not be redrawn during experimentation.

## Schema

| Column | Type | Description |
| --- | --- | --- |
| `comment_id` | string | `C00000`-style identifier |
| `text` | string | comment body |
| `comment_length` | integer | character count |
| `word_count` | integer | alphabetic-token count |
| `caps_ratio` | float | uppercase letters / alphabetic letters |
| `exclamation_count` | integer | `!` count |
| `second_person` | 0/1 | contains you / your / yourself |
| `url_count` | integer | `http://` or `https://` occurrences |
| `emoji_count` | integer | occurrences from a fixed emoji set |
| `toxic` | 0/1 | target label |
| `split` | string | `train` or `test` |

## Validation

`src/data.py` rejects:

- missing file or missing columns
- splits other than `train` / `test`
- labels outside `{0, 1}`
- missing feature values
- blank comments
- empty train or test partitions

## Privacy

No real comment, author, email address, IP address or platform identifier is present. Links use `example.com`. The lexicon and templates were authored for this repository.

## Known biases

- Templates are repetitive and English-only.
- Toxic and civil vocabulary are nearly disjoint, which inflates lexical separation.
- Style markers correlate with toxicity by construction, not because they are inherently hostile.
- Topics are neutral and workplace-flavored; the corpus excludes politics, identity and harassment campaigns.
- Label noise is uniform and random, unlike real annotation disagreement, which clusters around ambiguous cases.

## Appropriate use

Pipeline validation, regression testing, demos and teaching. Not suitable for estimating real-world moderation precision, recall or fairness, and not suitable for training a production moderation system without organic, consented, well-annotated data.
