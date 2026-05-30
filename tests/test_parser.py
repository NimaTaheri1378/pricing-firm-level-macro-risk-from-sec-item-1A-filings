from sec_risk_pricing.sec_edgar import extract_item_1a


def test_extract_item_1a_stops_before_item_1b():
    text = "Item 1. Business. Item 1A. Risk Factors Inflation may hurt us. Item 1B. Unresolved Staff Comments."
    section = extract_item_1a(text)
    assert "Inflation may hurt us" in section
    assert "Unresolved Staff Comments" not in section
