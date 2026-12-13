"""TF-IDF, character n-gram and style preprocessing."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import STAT_FEATURES, TEXT_COLUMN


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        max_features=6_000,
        sublinear_tf=True,
    )


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=6_000,
        sublinear_tf=True,
    )


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("word", word_vectorizer(), TEXT_COLUMN),
            ("char", char_vectorizer(), TEXT_COLUMN),
            ("num", numeric, STAT_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("clf", classifier),
        ]
    )


def build_text_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [("word", word_vectorizer(), TEXT_COLUMN)], remainder="drop"
                ),
            ),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "text": {
            "column": TEXT_COLUMN,
            "word_tfidf": "1-2 grams, sublinear, max 6000",
            "char_tfidf": "char_wb 3-5 grams, max 6000",
        },
        "stats": {
            "features": STAT_FEATURES,
            "impute": "median",
            "scale": "standard",
        },
        "feature_count": len(STAT_FEATURES) + 1,
    }
