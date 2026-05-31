from pathlib import Path

import pandas as pd

from sec_risk_pricing.manifest import read_json
from sec_risk_pricing.pipeline import (
    _effective_date_from_record,
    _parquet_tree,
    _score_topic_record,
    _to_naive_date,
    _topic_exposure_build,
)


def test_parquet_tree_ignores_partial_and_tmp_files(tmp_path: Path):
    final = tmp_path / "year=2006" / "part.parquet"
    partial = tmp_path / "year=2006" / "part.partial.parquet"
    tmp = tmp_path / "year=2006" / "part.parquet.tmp.parquet"
    final.parent.mkdir(parents=True)
    for path in [final, partial, tmp]:
        path.write_text("placeholder", encoding="utf-8")

    assert _parquet_tree(tmp_path) == [final]


def test_to_naive_date_normalizes_acceptance_datetime():
    dates = _to_naive_date(pd.Series(["2020-02-03T23:15:01.000Z", "2020-02-04"]))

    assert dates.iloc[0] == pd.Timestamp("2020-02-03")
    assert dates.iloc[1] == pd.Timestamp("2020-02-04")


def test_effective_date_prefers_acceptance_datetime():
    record = {"acceptance_datetime": "2020-02-03T23:15:01.000Z", "filing_date": "2020-02-04"}

    assert _effective_date_from_record(record) == "2020-02-03"


def test_score_topic_record_adds_filing_metadata():
    taxonomy = {"topics": {"inflation": {"seeds": ["inflation"]}}}
    record = {
        "cik": "123",
        "accession": "0000000123-20-000001",
        "form": "10-K",
        "filing_date": "2020-02-04",
        "acceptance_datetime": "2020-02-03T23:15:01.000Z",
        "item_1a_text": "Inflation pressure can increase input costs.",
        "item_1a_chars": 42,
    }

    rows = _score_topic_record(record, taxonomy)

    assert rows[0]["cik"] == "0000000123"
    assert rows[0]["effective_date"] == "2020-02-03"
    assert rows[0]["accession"] == "0000000123-20-000001"


def test_topic_exposure_build_writes_manifest(tmp_path: Path):
    taxonomy = {"topics": {"inflation": {"seeds": ["inflation"]}}}
    filing_path = tmp_path / "data" / "sec" / "item1a" / "year=2020" / "part.parquet"
    filing_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "cik": "123",
                "accession": "0000000123-20-000001",
                "form": "10-K",
                "filing_date": "2020-02-04",
                "acceptance_datetime": "2020-02-03T23:15:01.000Z",
                "item_1a_text": "Inflation pressure can increase input costs.",
                "item_1a_chars": 42,
            }
        ]
    ).to_parquet(filing_path, index=False)

    rows = _topic_exposure_build(tmp_path, taxonomy, workers=1)

    assert rows == {"2020": 1}
    out = tmp_path / "data" / "features" / "topic_scores" / "year=2020" / "part.parquet"
    scored = pd.read_parquet(out)
    assert scored.loc[0, "effective_date"] == "2020-02-03"
    manifest = read_json(tmp_path / "manifests" / "features" / "topic_scores" / "2020.json")
    assert manifest["filings"] == 1
    assert manifest["workers"] == 1
