from sec_risk_pricing.topics import score_topics


def test_score_topics_counts_seed_mentions():
    taxonomy = {"topics": {"inflation": {"seeds": ["inflation"]}}}
    scores = score_topics("Inflation pressure can increase raw material costs for the company.", taxonomy)
    assert scores.loc[0, "seed_mentions"] == 1
