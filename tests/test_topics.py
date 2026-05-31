import numpy as np

from sec_risk_pricing.topics import (
    representative_sentences,
    score_topics,
    score_topics_from_embeddings,
    topic_seed_texts,
)


def test_score_topics_counts_seed_mentions():
    taxonomy = {"topics": {"inflation": {"seeds": ["inflation"]}}}
    scores = score_topics("Inflation pressure can increase raw material costs for the company.", taxonomy)
    assert scores.loc[0, "seed_mentions"] == 1


def test_representative_sentences_is_deterministic_subset():
    text = " ".join(f"Sentence {i} has enough words to be retained by the splitter." for i in range(10))
    selected = representative_sentences(text, max_sentences=4)
    assert len(selected) == 4
    assert selected[0].startswith("Sentence 0")
    assert selected[-1].startswith("Sentence 9")


def test_topic_seed_texts_joins_taxonomy_seeds():
    taxonomy = {"topics": {"rates": {"seeds": ["interest rate", "borrowing cost"]}}}
    assert topic_seed_texts(taxonomy)["rates"] == "interest rate. borrowing cost"


def test_score_topics_from_embeddings_prefers_embedding_exposure():
    taxonomy = {"topics": {"inflation": {"seeds": ["inflation"]}, "rates": {"seeds": ["rates"]}}}
    text = "Inflation pressure can increase raw material costs for the company."
    sentence_embeddings = np.array([[1.0, 0.0]], dtype="float32")
    topic_embeddings = {
        "inflation": np.array([1.0, 0.0], dtype="float32"),
        "rates": np.array([0.0, 1.0], dtype="float32"),
    }

    scores = score_topics_from_embeddings(text, taxonomy, sentence_embeddings, topic_embeddings)
    inflation = scores[scores["topic"] == "inflation"].iloc[0]
    rates = scores[scores["topic"] == "rates"].iloc[0]

    assert inflation["method"] == "embedding_taxonomy"
    assert inflation["embedding_exposure"] > rates["embedding_exposure"]
    assert inflation["exposure"] == inflation["embedding_exposure"]
