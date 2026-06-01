from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sec_risk_pricing.manifest import read_json, write_manifest
from sec_risk_pricing.pipeline import (
    _build_daily_event_panel,
    _build_monthly_panel,
    _collapse_date_ranges,
    _daily_event_study_tables,
    _data_to_signal_diagram,
    _decile_spread_table,
    _embedding_pca_figure,
    _effective_date_from_record,
    _event_month_response,
    _figure_quality_checks,
    _future_compound_return,
    _heterogeneity_spread_tests,
    _industry_topic_heatmap,
    _lightgbm_importance_figure,
    _macro_conditioned_topic_spreads,
    _parquet_tree,
    _placebo_timing_tests,
    _rolling_rank_ic_figure,
    _sample_coverage_figure,
    _score_topic_record,
    _sec_item1a_pull,
    _shock_topic,
    _to_naive_date,
    _topic_cooccurrence_figure,
    _topic_exposure_build,
    _topic_managed_factor_discovery,
    _topic_year_heatmap,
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


def test_collapse_date_ranges_merges_touching_windows():
    ranges = [
        (pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-15")),
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-05")),
        (pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-08")),
    ]

    collapsed = _collapse_date_ranges(ranges)

    assert collapsed == [
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-08")),
        (pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-15")),
    ]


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


def test_sec_item1a_success_manifest_repairs_missing_accession(tmp_path: Path, monkeypatch):
    meta_path = tmp_path / "data" / "sec" / "submissions_metadata.parquet"
    meta_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "cik": "0000000123",
                "accession": "0000000123-20-000001",
                "form": "10-K",
                "filing_date": "2020-02-01",
                "acceptance_datetime": "2020-02-01T12:00:00.000Z",
                "primary_document": "a.htm",
            },
            {
                "cik": "0000000123",
                "accession": "0000000123-20-000002",
                "form": "10-K",
                "filing_date": "2020-02-02",
                "acceptance_datetime": "2020-02-02T12:00:00.000Z",
                "primary_document": "b.htm",
            },
        ]
    ).to_parquet(meta_path, index=False)

    existing = pd.DataFrame(
        [
            {
                "cik": "0000000123",
                "accession": "0000000123-20-000001",
                "form": "10-K",
                "filing_date": "2020-02-01",
                "acceptance_datetime": "2020-02-01T12:00:00.000Z",
                "primary_document": "a.htm",
                "item_1a_text": "Existing risk text.",
                "item_1a_chars": 19,
            }
        ]
    )
    out = tmp_path / "data" / "sec" / "item1a" / "year=2020" / "part.parquet"
    out.parent.mkdir(parents=True)
    existing.to_parquet(out, index=False)
    existing.to_parquet(out.with_suffix(".partial.parquet"), index=False)
    manifest = tmp_path / "manifests" / "sec" / "item1a" / "2020.json"
    write_manifest(manifest, "success", rows=1)

    calls: list[str] = []

    def fake_fetch_archive_document(cik, accession, primary_document, session=None):
        calls.append(accession)
        return "ITEM 1A. Risk Factors. Newly repaired risk text. ITEM 1B."

    monkeypatch.setattr(
        "sec_risk_pricing.pipeline.fetch_archive_document",
        fake_fetch_archive_document,
    )

    rows = _sec_item1a_pull(tmp_path, delay_seconds=0, workers=1)

    repaired = pd.read_parquet(out)
    final_manifest = read_json(manifest)
    assert rows == {"2020": 2}
    assert calls == ["0000000123-20-000002"]
    assert repaired["accession"].nunique() == 2
    assert final_manifest["missing_unique_accessions"] == 0
    assert final_manifest["metadata_unique_accessions"] == 2


def test_monthly_panel_uses_effective_dates_and_point_in_time_names(tmp_path: Path):
    crsp_path = tmp_path / "data" / "wrds" / "crsp_monthly" / "year=2020" / "part.parquet"
    crsp_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "permno": 10001,
                "date": "2020-01-31",
                "ret": 0.01,
                "dlret": 0.0,
                "prc": 10.0,
                "shrout": 100.0,
                "vol": 1000.0,
            },
            {
                "permno": 10001,
                "date": "2020-02-29",
                "ret": 0.02,
                "dlret": 0.0,
                "prc": 11.0,
                "shrout": 100.0,
                "vol": 1100.0,
            },
            {
                "permno": 10002,
                "date": "2020-02-29",
                "ret": 0.03,
                "dlret": 0.0,
                "prc": 12.0,
                "shrout": 100.0,
                "vol": 1200.0,
            },
        ]
    ).to_parquet(crsp_path, index=False)

    topics_path = tmp_path / "data" / "features" / "topic_scores" / "year=2020" / "part.parquet"
    topics_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "cik": "0000000123",
                "accession": "0000000123-20-000001",
                "form": "10-K",
                "filing_date": "2020-02-20",
                "acceptance_datetime": "2020-02-15T18:01:00.000Z",
                "effective_date": "2020-02-15",
                "topic": "inflation",
                "exposure": 0.5,
            }
        ]
    ).to_parquet(topics_path, index=False)

    company_path = tmp_path / "data" / "wrds" / "comp_company_cik.parquet"
    company_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"cik": "0000000123", "gvkey": "001234"}]).to_parquet(company_path, index=False)

    ccm_path = tmp_path / "data" / "wrds" / "ccm_link" / "year=2020" / "part.parquet"
    ccm_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "gvkey": "001234",
                "lpermno": 10001,
                "linkdt": "2010-01-01",
                "linkenddt": "2030-01-01",
                "linktype": "LC",
                "linkprim": "P",
            },
            {
                "gvkey": "001234",
                "lpermno": 10002,
                "linkdt": "2010-01-01",
                "linkenddt": "2030-01-01",
                "linktype": "LC",
                "linkprim": "P",
            },
        ]
    ).to_parquet(ccm_path, index=False)

    funda_path = tmp_path / "data" / "wrds" / "comp_funda" / "year=2019" / "part.parquet"
    funda_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "gvkey": "001234",
                "datadate": "2019-06-30",
                "at": 100.0,
                "lt": 40.0,
                "seq": 50.0,
                "txditc": 5.0,
                "pstkrv": 0.0,
                "ib": 10.0,
                "dltt": 20.0,
                "dlc": 5.0,
                "sic": "3570",
            }
        ]
    ).to_parquet(funda_path, index=False)

    names_path = tmp_path / "data" / "wrds" / "crsp_names" / "year=2020" / "part.parquet"
    names_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {"permno": 10001, "namedt": "2010-01-01", "nameendt": "2030-01-01", "shrcd": 10, "exchcd": 1},
            {"permno": 10002, "namedt": "2010-01-01", "nameendt": "2030-01-01", "shrcd": 12, "exchcd": 1},
        ]
    ).to_parquet(names_path, index=False)

    factors_path = tmp_path / "data" / "factors" / "french_factors_monthly.parquet"
    factors_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {"date": "2020-01-31", "mkt_rf": 0.01, "smb": 0.0, "hml": 0.0, "rf": 0.001},
            {"date": "2020-02-29", "mkt_rf": 0.02, "smb": 0.0, "hml": 0.0, "rf": 0.002},
        ]
    ).to_parquet(factors_path, index=False)

    rows = _build_monthly_panel(tmp_path)

    assert rows == 2
    panel = pd.read_parquet(tmp_path / "data" / "panel" / "monthly_panel.parquet")
    assert set(panel["permno"]) == {10001}
    jan = panel.loc[panel["date"] == pd.Timestamp("2020-01-31")].iloc[0]
    feb = panel.loc[panel["date"] == pd.Timestamp("2020-02-29")].iloc[0]
    assert pd.isna(jan["inflation"])
    assert feb["inflation"] == 0.5
    assert feb["d_inflation"] == 0.5
    assert round(feb["profitability"], 6) == round(10.0 / 55.0, 6)
    assert round(feb["leverage"], 6) == 0.25
    assert round(feb["book_to_market"], 6) == round(55.0 / (1100.0 / 1000.0), 6)
    assert round(jan["ret_excess"], 6) == 0.009
    assert round(jan["ret_fwd_excess_1m"], 6) == 0.018
    assert pd.isna(jan["ret_fwd_3m"])
    assert round(jan["turnover"], 6) == 10.0
    manifest = read_json(tmp_path / "manifests" / "panel" / "monthly_panel.json")
    assert manifest["rows"] == 2
    assert "profitability" in manifest["accounting_controls"]
    assert "turnover" in manifest["accounting_controls"]
    assert "ret_fwd_3m" in manifest["return_horizons"]
    assert manifest["factor_columns"] == ["hml", "mkt_rf", "rf", "smb"]


def test_future_compound_return_sorts_by_firm_date_before_horizon():
    panel = pd.DataFrame(
        [
            {"permno": 1, "date": "2020-03-31", "ret_adj": 0.30},
            {"permno": 1, "date": "2020-01-31", "ret_adj": 0.10},
            {"permno": 1, "date": "2020-02-29", "ret_adj": 0.20},
            {"permno": 2, "date": "2020-01-31", "ret_adj": 0.05},
            {"permno": 2, "date": "2020-02-29", "ret_adj": 0.06},
        ]
    )

    one_month = _future_compound_return(panel, 1)
    two_month = _future_compound_return(panel, 2)

    assert pd.isna(one_month.iloc[0])
    assert one_month.iloc[1] == 0.20
    assert one_month.iloc[2] == 0.30
    assert one_month.iloc[3] == 0.06
    assert pd.isna(two_month.iloc[0])
    assert round(two_month.iloc[1], 6) == 0.56
    assert pd.isna(two_month.iloc[2])


def test_topic_managed_factor_discovery_writes_pca_outputs(tmp_path: Path):
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    rows = []
    for date_idx, date in enumerate(dates):
        for permno in range(150):
            base = permno / 149
            rows.append(
                {
                    "date": date,
                    "permno": permno,
                    "inflation": base,
                    "rates": 1 - base,
                    "energy": (permno % 30) / 29,
                    "ret_fwd_1m": 0.01 * base - 0.004 * date_idx,
                }
            )
    panel = pd.DataFrame(rows)
    out_dir = tmp_path / "artifacts" / "tables"
    fig_dir = tmp_path / "artifacts" / "figures"
    public_fig_dir = tmp_path / "docs" / "figures"
    out_dir.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    public_fig_dir.mkdir(parents=True)

    metrics = _topic_managed_factor_discovery(
        panel,
        ["inflation", "rates", "energy"],
        out_dir,
        fig_dir,
        public_fig_dir,
        "ret_fwd_1m",
    )

    assert metrics["topic_factor_topics"] == 3
    assert metrics["topic_factor_count"] >= 1
    assert (out_dir / "topic_managed_portfolio_returns.csv").exists()
    assert (out_dir / "topic_factor_pca_loadings.csv").exists()
    assert (public_fig_dir / "latent_topic_factors.png").exists()


def test_embedding_pca_and_topic_heatmap_write_public_figures(tmp_path: Path):
    embedding_path = tmp_path / "data" / "features" / "filing_embeddings" / "year=2020" / "part.parquet"
    embedding_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "cik": f"{idx:010d}",
                "accession": f"0000000000-20-{idx:06d}",
                "form": "10-K",
                "filing_date": f"2020-0{idx + 1}-15",
                "embedding": [float(idx), float(idx + 1), float(idx + 2)],
            }
            for idx in range(4)
        ]
    ).to_parquet(embedding_path, index=False)
    panel = pd.DataFrame(
        [
            {"date": "2020-01-31", "inflation": 0.1, "rates": 0.2},
            {"date": "2021-01-31", "inflation": 0.4, "rates": 0.1},
        ]
    )
    out_dir = tmp_path / "artifacts" / "tables"
    fig_dir = tmp_path / "artifacts" / "figures"
    public_fig_dir = tmp_path / "docs" / "figures"
    fig_dir.mkdir(parents=True)
    public_fig_dir.mkdir(parents=True)

    pca_metrics = _embedding_pca_figure(tmp_path, out_dir, fig_dir, public_fig_dir)
    heat_metrics = _topic_year_heatmap(panel, ["inflation", "rates"], fig_dir, public_fig_dir)

    assert pca_metrics["embedding_pca_rows"] == 4
    assert heat_metrics["topic_year_heatmap_topics"] == 2
    assert (out_dir / "filing_embedding_pca_sample.csv").exists()
    assert (public_fig_dir / "filing_embedding_pca.png").exists()
    assert (public_fig_dir / "topic_year_heatmap.png").exists()


def test_proposal_grade_visual_pack_writes_public_figures(tmp_path: Path):
    rows = []
    dates = [pd.Timestamp("2020-01-31") + pd.offsets.MonthEnd(i) for i in range(8)]
    for month_idx, date in enumerate(dates):
        for firm_idx in range(80):
            exposure = firm_idx / 79
            rows.append(
                {
                    "date": date,
                    "permno": 10000 + firm_idx,
                    "sic": f"{20 + firm_idx % 8}00",
                    "inflation": exposure,
                    "rates": 1.0 - exposure,
                    "energy": 0.4 + 0.1 * ((firm_idx + month_idx) % 3),
                    "ret_fwd_1m": 0.01 * exposure + 0.001 * month_idx,
                }
            )
    panel = pd.DataFrame(rows)
    out_dir = tmp_path / "artifacts" / "tables"
    fig_dir = tmp_path / "artifacts" / "figures"
    public_fig_dir = tmp_path / "docs" / "figures"
    out_dir.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    public_fig_dir.mkdir(parents=True)
    topics = ["inflation", "rates", "energy"]

    sample_metrics = _sample_coverage_figure(panel, topics, out_dir, fig_dir, public_fig_dir)
    industry_metrics = _industry_topic_heatmap(panel, topics, out_dir, fig_dir, public_fig_dir)
    rolling_metrics = _rolling_rank_ic_figure(
        panel, topics, "ret_fwd_1m", out_dir, fig_dir, public_fig_dir
    )
    network_metrics = _topic_cooccurrence_figure(panel, topics, out_dir, fig_dir, public_fig_dir)
    diagram_metrics = _data_to_signal_diagram(fig_dir, public_fig_dir)
    importance_metrics = _lightgbm_importance_figure(
        pd.DataFrame(
            {
                "feature": ["inflation", "rates", "energy"],
                "importance": [10.0, 3.0, 5.0],
            }
        ),
        fig_dir,
        public_fig_dir,
    )

    assert sample_metrics["sample_coverage_years"] == 1
    assert industry_metrics["industry_topic_rows"] > 0
    assert rolling_metrics["rolling_rank_ic_months"] == 8
    assert network_metrics["topic_cooccurrence_topics"] == 3
    assert diagram_metrics["data_to_signal_diagram"] == 1
    assert importance_metrics["lightgbm_importance_features"] == 3
    assert (out_dir / "topic_industry_year.csv").exists()
    assert (out_dir / "rolling_rank_ic_mean.csv").exists()
    assert (public_fig_dir / "sample_coverage_by_year.png").exists()
    assert (public_fig_dir / "industry_topic_heatmap.png").exists()
    assert (public_fig_dir / "rolling_rank_ic.png").exists()
    assert (public_fig_dir / "topic_cooccurrence_network.png").exists()
    assert (public_fig_dir / "data_to_signal_pipeline.png").exists()
    assert (public_fig_dir / "lightgbm_feature_importance.png").exists()


def test_empirical_timing_heterogeneity_and_macro_tables(tmp_path: Path):
    dates = pd.date_range("2020-01-31", periods=5, freq="ME")
    rows = []
    for month_idx, date in enumerate(dates):
        for firm_idx in range(160):
            exposure = firm_idx / 159
            rows.append(
                {
                    "date": date,
                    "permno": 10000 + firm_idx,
                    "rates": exposure,
                    "inflation": 1.0 - exposure,
                    "ret_fwd_1m": 0.012 * exposure + 0.0005 * month_idx,
                    "market_equity": 100.0 + firm_idx,
                    "book_to_market": 0.2 + 0.8 * (1.0 - exposure),
                }
            )
    panel = pd.DataFrame(rows)
    panel["market_equity"] = panel["market_equity"].astype("Float64")
    panel["book_to_market"] = panel["book_to_market"].astype("Float64")
    panel.loc[0, "market_equity"] = pd.NA
    panel.loc[1, "book_to_market"] = pd.NA
    macro_path = tmp_path / "data" / "macro" / "macro_shocks.parquet"
    macro_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {"series_id": "FEDFUNDS", "date": "2020-01-15", "shock_z36": 2.0},
            {"series_id": "FEDFUNDS", "date": "2020-02-15", "shock_z36": -1.8},
        ]
    ).to_parquet(macro_path, index=False)
    out_dir = tmp_path / "artifacts" / "tables"
    out_dir.mkdir(parents=True)

    timing = _placebo_timing_tests(panel, ["rates", "inflation"], out_dir)
    heterogeneity = _heterogeneity_spread_tests(panel, ["rates", "inflation"], out_dir)
    macro = _macro_conditioned_topic_spreads(tmp_path, panel, ["rates", "inflation"], out_dir)

    assert timing["placebo_timing_topics"] == 2
    assert heterogeneity["heterogeneity_topics"] == 2
    assert macro["macro_conditioned_topics"] == 1
    assert (out_dir / "placebo_timing_summary.csv").exists()
    assert (out_dir / "heterogeneity_topic_spread_summary.csv").exists()
    assert (out_dir / "macro_conditioned_topic_spread_summary.csv").exists()


def test_event_month_response_writes_topic_event_tables(tmp_path: Path):
    macro_path = tmp_path / "data" / "macro" / "macro_shocks.parquet"
    macro_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [{"series_id": "FEDFUNDS", "date": "2020-01-15", "shock_z36": 2.0}]
    ).to_parquet(macro_path, index=False)
    rows = []
    for permno in range(10000, 10250):
        exposure = (permno - 10000) / 249
        for date, ret in [
            ("2020-01-31", 0.0),
            ("2020-02-29", exposure * 0.01),
            ("2020-03-31", 0.0),
            ("2020-04-30", 0.0),
        ]:
            rows.append({"permno": permno, "date": date, "ret_adj": ret, "rates": exposure})
    panel = pd.DataFrame(rows)
    out_dir = tmp_path / "artifacts" / "tables"
    out_dir.mkdir(parents=True)

    metrics = _event_month_response(tmp_path, panel, ["rates"], out_dir)

    assert _shock_topic("FEDFUNDS") == "rates"
    assert metrics["event_response_rows"] >= 1
    assert (out_dir / "event_month_local_projection_proxy.csv").exists()
    assert (out_dir / "event_month_response_summary.csv").exists()


def test_figure_quality_checks_writes_manifest(tmp_path: Path):
    fig_dir = tmp_path / "docs" / "figures"
    fig_dir.mkdir(parents=True)
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    fig.tight_layout()
    fig.savefig(fig_dir / "check.png", dpi=100)
    plt.close(fig)

    metrics = _figure_quality_checks(tmp_path)

    manifest = read_json(tmp_path / "manifests" / "results" / "figure_quality.json")
    table = pd.read_csv(tmp_path / "artifacts" / "tables" / "figure_quality_checks.csv")
    assert metrics["figure_quality_pass"] is True
    assert manifest["status"] == "success"
    assert table.loc[0, "bytes"] > 0
    assert table.loc[0, "pixel_std"] > 0


def test_daily_event_panel_and_study_tables(tmp_path: Path):
    macro_path = tmp_path / "data" / "macro" / "macro_shocks.parquet"
    macro_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [{"series_id": "FEDFUNDS", "date": "2020-01-15", "shock_z36": 2.5}]
    ).to_parquet(macro_path, index=False)

    permnos = list(range(10000, 10120))
    daily_rows = []
    for permno in permnos:
        exposure = (permno - permnos[0]) / (permnos[-1] - permnos[0])
        for date in pd.date_range("2020-01-15", "2020-02-14", freq="D"):
            ret = 0.0 if date == pd.Timestamp("2020-01-15") else exposure * 0.001
            daily_rows.append({"permno": permno, "date": date, "ret": ret, "prc": 20.0})
    daily_path = tmp_path / "data" / "wrds" / "crsp_daily_events" / "year=2020" / "part.parquet"
    daily_path.parent.mkdir(parents=True)
    pd.DataFrame(daily_rows).to_parquet(daily_path, index=False)

    topic_rows = []
    company_rows = []
    ccm_rows = []
    names_rows = []
    for idx, permno in enumerate(permnos):
        cik = str(1_000_000 + idx).zfill(10)
        gvkey = f"{idx + 1:06d}"
        exposure = idx / (len(permnos) - 1)
        topic_rows.append(
            {
                "cik": cik,
                "accession": f"{cik}-20-000001",
                "form": "10-K",
                "filing_date": "2020-01-01",
                "effective_date": "2020-01-01",
                "topic": "rates",
                "exposure": exposure,
            }
        )
        company_rows.append({"cik": cik, "gvkey": gvkey})
        ccm_rows.append(
            {
                "gvkey": gvkey,
                "lpermno": permno,
                "linkdt": "2010-01-01",
                "linkenddt": "2030-01-01",
                "linktype": "LC",
                "linkprim": "P",
            }
        )
        names_rows.append(
            {
                "permno": permno,
                "namedt": "2010-01-01",
                "nameendt": "2030-01-01",
                "shrcd": 10,
                "exchcd": 1,
            }
        )

    topics_path = tmp_path / "data" / "features" / "topic_scores" / "year=2020" / "part.parquet"
    topics_path.parent.mkdir(parents=True)
    pd.DataFrame(topic_rows).to_parquet(topics_path, index=False)

    company_path = tmp_path / "data" / "wrds" / "comp_company_cik.parquet"
    company_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(company_rows).to_parquet(company_path, index=False)

    ccm_path = tmp_path / "data" / "wrds" / "ccm_link" / "year=2020" / "part.parquet"
    ccm_path.parent.mkdir(parents=True)
    pd.DataFrame(ccm_rows).to_parquet(ccm_path, index=False)

    names_path = tmp_path / "data" / "wrds" / "crsp_names" / "year=2020" / "part.parquet"
    names_path.parent.mkdir(parents=True)
    pd.DataFrame(names_rows).to_parquet(names_path, index=False)

    rows = _build_daily_event_panel(tmp_path, pre_days=0, post_days=30)

    assert rows == 120 * 31
    panel = pd.read_parquet(tmp_path / "data" / "panel" / "daily_event_panel.parquet")
    assert set(panel["event_topic"]) == {"rates"}
    assert panel["event_topic_exposure"].notna().all()
    manifest = read_json(tmp_path / "manifests" / "panel" / "daily_event_panel.json")
    assert manifest["rows"] == rows

    out_dir = tmp_path / "artifacts" / "tables"
    fig_dir = tmp_path / "artifacts" / "figures"
    public_fig_dir = tmp_path / "docs" / "figures"
    metrics = _daily_event_study_tables(
        tmp_path,
        out_dir,
        fig_dir,
        public_fig_dir,
        horizons=[1, 5, 20],
    )

    assert metrics["daily_event_study_rows"] == 3
    assert (out_dir / "daily_event_study_returns.csv").exists()
    assert (out_dir / "daily_event_study_summary.csv").exists()
    assert (public_fig_dir / "rates_daily_event_response.png").exists()


def test_decile_spread_table_records_topic_memberships(tmp_path: Path):
    months = pd.date_range("2020-01-31", periods=3, freq="ME")
    rows = []
    for date in months:
        for permno in range(1, 151):
            exposure = permno / 150
            rows.append(
                {
                    "date": date,
                    "permno": permno,
                    "climate": exposure,
                    "ret_fwd_1m": exposure * 0.01,
                }
            )
    panel = pd.DataFrame(rows)

    out_dir = tmp_path / "artifacts" / "tables"
    fig_dir = tmp_path / "artifacts" / "figures"
    public_fig_dir = tmp_path / "docs" / "figures"
    out_dir.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    public_fig_dir.mkdir(parents=True)

    metrics = _decile_spread_table(panel, ["climate"], out_dir, fig_dir, public_fig_dir)

    assert metrics["decile_spread_topics"] == 1
    summary = pd.read_csv(out_dir / "topic_decile_spread_summary.csv")
    assert "bucket_turnover" in summary.columns
    assert summary.loc[0, "topic"] == "climate"
