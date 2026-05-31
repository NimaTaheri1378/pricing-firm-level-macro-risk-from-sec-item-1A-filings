import pandas as pd

from sec_risk_pricing.macro_data import (
    _bea_api_error,
    _latest_alfred_realtime_values,
    _safe_series_id,
)


def test_bea_api_error_detects_results_error_shape():
    payload = {
        "BEAAPI": {
            "Results": {
                "Error": {
                    "APIErrorCode": "4",
                    "APIErrorDescription": "This UserId is not active.",
                }
            }
        }
    }

    assert _bea_api_error(payload)["APIErrorCode"] == "4"


def test_bea_api_error_returns_none_without_error():
    assert _bea_api_error({"BEAAPI": {"Results": {"Data": []}}}) is None


def test_safe_series_id_sanitizes_path_characters():
    assert _safe_series_id("A/B:CPI") == "A_B_CPI"


def test_latest_alfred_realtime_values_uses_only_vintage_available_observation():
    frame = pd.DataFrame(
        [
            {
                "series_id": "CPIAUCSL",
                "date": "2020-01-01",
                "realtime_start": "2020-02-14",
                "value": "100.0",
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-02-01",
                "realtime_start": "2020-02-14",
                "value": "101.0",
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-03-01",
                "realtime_start": "2020-02-14",
                "value": "999.0",
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-02-01",
                "realtime_start": "2020-03-14",
                "value": "102.0",
            },
        ]
    )

    realtime = _latest_alfred_realtime_values(frame)

    assert list(realtime["date"].dt.strftime("%Y-%m-%d")) == ["2020-02-14", "2020-03-14"]
    assert list(realtime["observation_date"].dt.strftime("%Y-%m-%d")) == [
        "2020-02-01",
        "2020-02-01",
    ]
    assert list(realtime["value"]) == [101.0, 102.0]
