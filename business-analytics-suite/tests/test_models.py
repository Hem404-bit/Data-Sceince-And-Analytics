import pytest

from src import churn_model, house_model, sales_analysis
from src.config import CHURN_MODEL_PATH, HOUSE_MODEL_PATH
from src.data_loader import load_sales

pytestmark = pytest.mark.skipif(not (CHURN_MODEL_PATH.exists() and HOUSE_MODEL_PATH.exists()),
                                reason="run `python -m src.train` first")

NEW_RISKY = {"Tenure": 2, "MonthlyCharges": 180, "TotalCharges": 360, "Contract": "Month-to-month",
             "PaymentMethod": "Electronic Check", "PaperlessBilling": "Yes", "SeniorCitizen": 0}
LOYAL = {"Tenure": 60, "MonthlyCharges": 50, "TotalCharges": 3000, "Contract": "Two year",
         "PaymentMethod": "Bank Transfer", "PaperlessBilling": "No", "SeniorCitizen": 1}


def test_churn_predictions_are_sensible():
    bundle = churn_model.load_bundle()
    risky, loyal = churn_model.predict(bundle, [NEW_RISKY, LOYAL])
    assert 0 <= loyal["churn_probability"] <= 1
    assert risky["churn_probability"] > loyal["churn_probability"]
    assert risky["will_churn"] and not loyal["will_churn"]


def test_house_price_rules():
    bundle = house_model.load_bundle()
    base = {"Area": 2000, "Bedrooms": 3, "Bathrooms": 2, "Age": 10, "Location": "Suburb", "Property_Type": "House"}
    bigger = {**base, "Area": 3000}
    city = {**base, "Location": "City Center"}
    older = {**base, "Age": 30}
    p_base, p_big, p_city, p_old = [r["predicted_price"] for r in house_model.predict(bundle, [base, bigger, city, older])]
    assert p_big > p_base and p_city > p_base and p_old < p_base


def test_house_model_is_accurate():
    assert house_model.load_bundle()["metrics"]["r2"] > 0.95


def test_forecast_shape():
    weekly = sales_analysis.weekly_revenue(load_sales())
    fc = sales_analysis.forecast(weekly, "Historical mean", weeks=3, mae=1000)
    assert len(fc) == 3 and (fc["high"] >= fc["forecast"]).all() and (fc["low"] >= 0).all()
