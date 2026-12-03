import pytest
from fastapi.testclient import TestClient

from deployment.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # runs startup (loads models)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["models_loaded"] is True


def test_churn_endpoint(client):
    r = client.post("/predict/churn", json={"Tenure": 2, "MonthlyCharges": 180, "TotalCharges": 360,
                                            "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
                                            "PaperlessBilling": "Yes", "SeniorCitizen": 0})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1 and body["risk_band"] in {"Low", "Medium", "High"}


def test_churn_rejects_bad_input(client):
    r = client.post("/predict/churn", json={"Tenure": -1, "MonthlyCharges": 50, "TotalCharges": 100,
                                            "Contract": "Weekly", "PaymentMethod": "Cash",
                                            "PaperlessBilling": "Maybe", "SeniorCitizen": 3})
    assert r.status_code == 422


def test_house_endpoint(client):
    r = client.post("/predict/house-price", json={"Area": 2500, "Bedrooms": 3, "Bathrooms": 2, "Age": 10,
                                                  "Location": "Suburb", "Property_Type": "House"})
    assert r.status_code == 200 and r.json()["predicted_price"] > 0


def test_sales_endpoints(client):
    s = client.get("/sales/summary").json()
    assert s["kpis"]["orders"] == 100
    f = client.get("/sales/forecast", params={"weeks": 4}).json()
    assert len(f["forecast"]) == 4
