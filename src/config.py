"""Project paths and toxic-comment moderation settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "comments.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3
DECISION_THRESHOLD = 0.5

TARGET = "toxic"
CLASS_NAMES = {0: "civil", 1: "toxic"}
CLASS_LABELS = [0, 1]

TEXT_COLUMN = "text"
STAT_FEATURES = [
    "comment_length",
    "word_count",
    "caps_ratio",
    "exclamation_count",
    "second_person",
    "url_count",
    "emoji_count",
]
FEATURE_NAMES = [TEXT_COLUMN] + STAT_FEATURES

FEATURE_GROUPS = {
    "lexical": ["text"],
    "style": ["caps_ratio", "exclamation_count", "second_person"],
    "structure": ["comment_length", "word_count", "url_count", "emoji_count"],
}

TOXIC_WORDS = {
    "idiot",
    "idiotic",
    "stupid",
    "dumbest",
    "moronic",
    "imbecile",
    "garbage",
    "trash",
    "pathetic",
    "loser",
    "clown",
    "brain-dead",
    "nonsense",
    "worthless",
    "shut",
    "quit",
}
