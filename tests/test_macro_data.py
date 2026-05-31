from sec_risk_pricing.macro_data import _bea_api_error, _safe_series_id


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
