"""Prediction API for the Business Analytics Suite.

Run locally:   uvicorn deployment.api.main:app --reload
Docs:          http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import churn_model, house_model, sales_analysis
from src.config import CHURN_MODEL_PATH, HOUSE_MODEL_PATH
from src.data_loader import load_sales

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup (train them first if they don't exist yet)."""
    if not (CHURN_MODEL_PATH.exists() and HOUSE_MODEL_PATH.exists()):
        from src.train import main as train_all
        train_all()
    STATE["churn"] = churn_model.load_bundle()
    STATE["house"] = house_model.load_bundle()
    sales = load_sales()
    weekly = sales_analysis.weekly_revenue(sales)
    bt = sales_analysis.backtest_summary(sales_analysis.backtest(weekly))
    STATE.update(sales=sales, weekly=weekly, backtest=bt)
    yield
    STATE.clear()


app = FastAPI(title="Business Analytics Suite API", version="1.0.0",
              description="Churn prediction, house price estimation and sales analytics.",
              lifespan=lifespan)


# ---------- Request schemas (validation happens automatically) ----------
class Customer(BaseModel):
    Tenure: int = Field(..., ge=0, le=120, examples=[3])
    MonthlyCharges: float = Field(..., gt=0, le=1000, examples=[150])
    TotalCharges: float = Field(..., ge=0, examples=[450])
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal["Credit Card", "Bank Transfer", "Electronic Check"]
    PaperlessBilling: Literal["Yes", "No"]
    SeniorCitizen: Literal[0, 1]


class Property(BaseModel):
    Area: float = Field(..., gt=100, le=20000, examples=[2500])
    Bedrooms: int = Field(..., ge=0, le=20, examples=[3])
    Bathrooms: int = Field(..., ge=0, le=20, examples=[2])
    Age: int = Field(..., ge=0, le=200, examples=[10])
    Location: Literal["Rural", "Suburb", "City Center"]
    Property_Type: Literal["House", "Villa", "Apartment"]


# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "churn" in STATE and "house" in STATE}


@app.post("/predict/churn")
def predict_churn(customer: Customer):
    result = churn_model.predict(STATE["churn"], [customer.model_dump()])[0]
    result["threshold"] = STATE["churn"]["threshold"]
    return result


@app.post("/predict/house-price")
def predict_house_price(prop: Property):
    return house_model.predict(STATE["house"], [prop.model_dump()])[0]


@app.get("/sales/summary")
def sales_summary():
    df = STATE["sales"]
    return {
        "kpis": sales_analysis.kpis(df),
        "by_product": sales_analysis.breakdown(df, "Product").round(2).reset_index().to_dict(orient="records"),
        "by_region": sales_analysis.breakdown(df, "Region").round(2).reset_index().to_dict(orient="records"),
        "weekly": [{"week": w.strftime("%Y-%m-%d"), "revenue": float(v)} for w, v in STATE["weekly"].items()],
    }


@app.get("/sales/forecast")
def sales_forecast(weeks: int = Query(4, ge=1, le=12)):
    bt = STATE["backtest"]
    method = bt.index[0]
    fc = sales_analysis.forecast(STATE["weekly"], method, weeks=weeks, mae=float(bt.loc[method, "mae"]))
    if fc.empty:
        raise HTTPException(status_code=500, detail="Forecast failed")
    return {"method": method, "backtest_mae": round(float(bt.loc[method, "mae"]), 2),
            "forecast": [{"week": r.week.strftime("%Y-%m-%d"), "forecast": round(r.forecast, 2),
                          "low": round(r.low, 2), "high": round(r.high, 2)} for r in fc.itertuples()]}
