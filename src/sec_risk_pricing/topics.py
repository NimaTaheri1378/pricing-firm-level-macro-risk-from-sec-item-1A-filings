from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 40]


def representative_sentences(text: str, max_sentences: int = 32) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return sentences
    positions = np.linspace(0, len(sentences) - 1, max_sentences).round().astype(int)
    return [sentences[int(pos)] for pos in sorted(set(positions))]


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
                "seed_exposure": counts["mentions"] / max(counts["sentences"], 1),
                "exposure": counts["mentions"] / max(counts["sentences"], 1),
                "method": "seed",
            }
        )
    return pd.DataFrame(topic_rows)


def topic_seed_texts(taxonomy: dict[str, Any]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for topic, spec in taxonomy.get("topics", {}).items():
        seeds = [str(seed).strip() for seed in spec.get("seeds", []) if str(seed).strip()]
        texts[topic] = ". ".join(seeds) if seeds else str(topic).replace("_", " ")
    return texts


def _as_2d_float_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype="float32")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def _normalise_rows(array: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(array, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return array / denom


def score_topics_from_embeddings(
    text: str,
    taxonomy: dict[str, Any],
    sentence_embeddings: Any,
    topic_embeddings: dict[str, Any],
) -> pd.DataFrame:
    seed_scores = score_topics(text, taxonomy).set_index("topic")
    if seed_scores.empty:
        return seed_scores.reset_index()
    sentence_matrix = _as_2d_float_array(sentence_embeddings)
    if sentence_matrix.size == 0 or not topic_embeddings:
        out = seed_scores.reset_index()
        out["embedding_exposure"] = np.nan
        out["embedding_max_similarity"] = np.nan
        out["embedding_mean_top3"] = np.nan
        return out
    sentence_matrix = _normalise_rows(sentence_matrix)

    rows: list[dict[str, Any]] = []
    for topic in seed_scores.index:
        topic_vec = topic_embeddings.get(str(topic))
        if topic_vec is None:
            max_sim = np.nan
            mean_top3 = np.nan
            embedding_exposure = np.nan
        else:
            vector = _normalise_rows(_as_2d_float_array(topic_vec))[0]
            sims = sentence_matrix @ vector
            max_sim = float(np.max(sims)) if len(sims) else np.nan
            top_n = min(3, len(sims))
            mean_top3 = float(np.mean(np.sort(sims)[-top_n:])) if top_n else np.nan
            embedding_exposure = max(0.0, mean_top3) if np.isfinite(mean_top3) else np.nan
        seed = seed_scores.loc[topic].to_dict()
        seed["topic"] = topic
        seed["embedding_exposure"] = embedding_exposure
        seed["embedding_max_similarity"] = max_sim
        seed["embedding_mean_top3"] = mean_top3
        seed["exposure"] = (
            embedding_exposure if np.isfinite(embedding_exposure) else seed.get("seed_exposure", 0.0)
        )
        seed["method"] = "embedding_taxonomy"
        rows.append(seed)
    return pd.DataFrame(rows)
