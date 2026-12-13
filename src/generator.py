"""Deterministic synthetic comment stream for moderation experiments."""

from __future__ import annotations

import random

from .config import CLASS_NAMES, TARGET, TEXT_COLUMN
from .text import compute_text_stats

TOPICS = [
    "release",
    "roadmap",
    "pricing",
    "migration",
    "API",
    "tutorial",
    "benchmark",
    "design",
    "policy",
    "update",
    "onboarding",
    "billing",
    "latency",
    "docs",
]

CIVIL_TEMPLATES = [
    "Thanks for the detailed write-up on the {topic}. The examples made the trade-offs clear.",
    "I disagree with the {topic} decision, but I see why the team chose it.",
    "Could you share the source for the {topic} numbers? I would like to read more.",
    "Great work on the {topic} update. The migration notes are especially useful.",
    "I had a different experience with the {topic}; here is what worked for me.",
    "This is a thoughtful take on the {topic}. One question: how does it scale?",
    "We tried a similar {topic} approach last quarter and learned a lot from it.",
    "The {topic} section could use one more example, but overall this is solid.",
    "Thanks for documenting the {topic} process. I bookmarked it for our next sprint.",
    "Interesting {topic} benchmark. The methodology looks reasonable to me.",
    "I appreciate the nuance here. The {topic} discussion is often oversimplified.",
    "Nice summary of the {topic} trade-offs. Do you plan a follow-up post?",
    "Our team hit the same {topic} issue; the workaround in step three helped.",
    "Respectfully, I think the {topic} estimate is optimistic, but I could be wrong.",
    "This {topic} guide is clear and practical. The checklist is a nice touch.",
    "Would it be possible to add a {topic} example for smaller teams?",
    "I tested the {topic} change on staging and it behaved as described.",
    "Good point about the {topic} costs. I had not considered the maintenance burden.",
]

TOXIC_TEMPLATES = [
    "This {topic} take is complete garbage. You have no idea what you are talking about.",
    "Anyone defending this {topic} nonsense is an idiot.",
    "Shut up about {topic}. Nobody cares what you think.",
    "You are pathetic and your {topic} post is trash.",
    "What a stupid {topic} opinion. Delete this.",
    "This is the dumbest {topic} argument I have read all year.",
    "Get lost with your worthless {topic} hot take.",
    "You clearly lack the brains to understand the {topic} data.",
    "That {topic} idea is moronic and so is anyone who supports it.",
    "Stop posting your idiotic {topic} rants here.",
    "Your {topic} analysis is a joke. Do everyone a favor and quit.",
    "What an absolute clown take on the {topic}. Embarrassing.",
    "Nobody wants your garbage {topic} opinions, loser.",
    "Are you really this clueless about the {topic}? Pathetic.",
    "This {topic} post is brain-dead nonsense from start to finish.",
    "Go away, troll. Your {topic} comments are a waste of space.",
    "You must be an imbecile to believe that {topic} garbage.",
    "Terrible {topic} take. You should be ashamed of yourself.",
    "The {topic} crowd is full of morons, and you fit right in.",
    "Delete your account. Your {topic} nonsense makes this place worse.",
]

CIVIL_SUFFIXES = ["", "", "", " Thanks again.", " Curious what others think.", " Happy to share our notes."]
TOXIC_SUFFIXES = ["", "", " Unbelievable.", " Just stop.", " Absolutely pathetic."]
EMOJIS = ["🙂", "👍", "🎉", "🙄", "🔥", "💀"]


def _variant(rng: random.Random, template: str, toxic: bool) -> str:
    text = template.format(topic=rng.choice(TOPICS))
    if toxic:
        text += rng.choice(TOXIC_SUFFIXES)
        if rng.random() < 0.45:
            text = text.upper()
        if rng.random() < 0.30:
            text = f"Seriously, {text}" if rng.random() < 0.5 else f"{text}!!!"
    else:
        text += rng.choice(CIVIL_SUFFIXES)
        if rng.random() < 0.25:
            text = f"{text} https://example.com/{rng.choice(TOPICS)}"
        if rng.random() < 0.20:
            text = f"{text} {rng.choice(EMOJIS)}"
    return text


def _comment(rng: random.Random, index: int) -> dict:
    toxic = int(rng.random() < 0.42)
    templates = TOXIC_TEMPLATES if toxic else CIVIL_TEMPLATES
    text = _variant(rng, rng.choice(templates), bool(toxic))
    row = {"comment_id": f"C{index:05d}", TEXT_COLUMN: text}
    row.update(compute_text_stats(text))
    label = toxic
    if rng.random() < 0.04:
        label = 1 - toxic
    row[TARGET] = label
    return row


def build_dataset(train_rows: int = 3_200, test_rows: int = 800, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = [_comment(rng, index) for index in range(train_rows + test_rows)]
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["split"] = "train" if index < train_rows else "test"
        row["comment_id"] = f"C{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        CLASS_NAMES[label]: sum(row[TARGET] == label for row in selected)
        for label in CLASS_NAMES
    }
