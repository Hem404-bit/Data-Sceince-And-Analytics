"""Data quality checks. Each function returns a list of problems (empty list = clean data)."""
import pandas as pd

CHURN_SCHEMA = {
    "required": ["CustomerID", "Tenure", "MonthlyCharges", "TotalCharges", "Contract",
                 "PaymentMethod", "PaperlessBilling", "SeniorCitizen", "Churn"],
    "categories": {
        "Contract": {"Month-to-month", "One year", "Two year"},
        "PaymentMethod": {"Credit Card", "Bank Transfer", "Electronic Check"},
        "PaperlessBilling": {"Yes", "No"},
    },
    "ranges": {"Tenure": (0, 120), "MonthlyCharges": (0, 1000), "TotalCharges": (0, 100000),
               "SeniorCitizen": (0, 1), "Churn": (0, 1)},
    "id": "CustomerID",
}

HOUSE_SCHEMA = {
    "required": ["Property_ID", "Area", "Bedrooms", "Bathrooms", "Age", "Location", "Property_Type", "Price"],
    "categories": {
        "Location": {"Rural", "Suburb", "City Center"},
        "Property_Type": {"House", "Villa", "Apartment"},
    },
    "ranges": {"Area": (100, 20000), "Bedrooms": (0, 20), "Bathrooms": (0, 20), "Age": (0, 200),
               "Price": (1, 1e10)},
    "id": "Property_ID",
}

SALES_SCHEMA = {
    "required": ["Date", "Product", "Quantity", "Price", "Customer_ID", "Region", "Total_Sales"],
    "categories": {
        "Product": {"Phone", "Laptop", "Tablet", "Headphones", "Monitor"},
        "Region": {"North", "South", "East", "West"},
    },
    "ranges": {"Quantity": (1, 1000), "Price": (1, 1e7), "Total_Sales": (1, 1e9)},
    "id": None,
}


def _check(df: pd.DataFrame, schema: dict) -> list[str]:
    issues = []
    missing_cols = [c for c in schema["required"] if c not in df.columns]
    if missing_cols:
        return [f"Missing columns: {missing_cols}"]

    nulls = df[schema["required"]].isnull().sum()
    for col, n in nulls[nulls > 0].items():
        issues.append(f"{col}: {n} missing values")

    if schema["id"] and df[schema["id"]].duplicated().any():
        issues.append(f"{schema['id']}: {df[schema['id']].duplicated().sum()} duplicate IDs")

    for col, allowed in schema["categories"].items():
        bad = set(df[col].dropna().unique()) - allowed
        if bad:
            issues.append(f"{col}: unexpected values {sorted(bad)}")

    for col, (lo, hi) in schema["ranges"].items():
        out = (~df[col].between(lo, hi)).sum()
        if out:
            issues.append(f"{col}: {out} values outside [{lo}, {hi}]")
    return issues


def validate_churn(df: pd.DataFrame) -> list[str]:
    return _check(df, CHURN_SCHEMA)


def validate_houses(df: pd.DataFrame) -> list[str]:
    return _check(df, HOUSE_SCHEMA)


def validate_sales(df: pd.DataFrame) -> list[str]:
    issues = _check(df, SALES_SCHEMA)
    if not issues:
        wrong_total = (df["Quantity"] * df["Price"] != df["Total_Sales"]).sum()
        if wrong_total:
            issues.append(f"Total_Sales: {wrong_total} rows where Quantity x Price != Total_Sales")
    return issues


def quality_report(name: str, df: pd.DataFrame, issues: list[str]) -> dict:
    return {"dataset": name, "rows": len(df), "columns": df.shape[1],
            "status": "PASS" if not issues else "FAIL", "issues": issues}
