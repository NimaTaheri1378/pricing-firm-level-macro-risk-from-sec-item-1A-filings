from pathlib import Path

import pandas as pd

from sec_risk_pricing.pipeline import _parquet_tree, _to_naive_date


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
