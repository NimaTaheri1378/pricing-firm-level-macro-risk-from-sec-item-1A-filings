from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 40]


def score_topics(text: str, taxonomy: dict[str, Any]) -> pd.DataFrame:
    sentences = split_sentences(text)
    topic_rows = []
    for topic, spec in taxonomy.get("topics", {}).items():
        seeds = [seed.lower() for seed in spec.get("seeds", [])]
        counts = Counter()
        for sent in sentences:
            low = sent.lower()
            counts["mentions"] += sum(1 for seed in seeds if seed in low)
            counts["sentences"] += 1
        topic_rows.append(
            {
                "topic": topic,
                "seed_mentions": counts["mentions"],
                "sentence_count": counts["sentences"],
                "exposure": counts["mentions"] / max(counts["sentences"], 1),
            }
        )
    return pd.DataFrame(topic_rows)
