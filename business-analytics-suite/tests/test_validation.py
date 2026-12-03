from src.data_loader import load_churn, load_houses, load_sales
from src.validation import validate_churn, validate_houses, validate_sales


def test_raw_data_is_clean():
    assert validate_churn(load_churn()) == []
    assert validate_houses(load_houses()) == []
    assert validate_sales(load_sales()) == []


def test_validation_catches_bad_rows():
    df = load_churn().head(10).copy()
    df.loc[0, "Contract"] = "Weekly"
    df.loc[1, "Tenure"] = -5
    df.loc[2, "CustomerID"] = df.loc[3, "CustomerID"]
    issues = " ".join(validate_churn(df))
    assert "Contract" in issues and "Tenure" in issues and "duplicate" in issues


def test_sales_total_rule():
    df = load_sales().head(5).copy()
    df.loc[0, "Total_Sales"] += 1
    assert any("Quantity x Price" in i for i in validate_sales(df))
