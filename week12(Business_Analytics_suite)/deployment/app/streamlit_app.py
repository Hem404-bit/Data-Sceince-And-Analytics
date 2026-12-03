"""Web frontend for the Business Analytics Suite. It calls the FastAPI service.

Run locally (API must be running):   streamlit run deployment/app/streamlit_app.py
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Business Analytics Suite", layout="wide")
st.title("Business Analytics Suite")
st.caption("Churn prediction · House price estimation · Sales analytics")


def call(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"Could not reach the API at {API_URL}{path}: {e}")
        st.stop()


health = call("GET", "/health")
st.sidebar.success(f"API connected · models loaded: {health['models_loaded']}")
st.sidebar.write(f"API: `{API_URL}`")

churn_tab, house_tab, sales_tab = st.tabs(["Customer churn", "House prices", "Sales analytics"])

# ---------------- Churn ----------------
with churn_tab:
    st.subheader("Will this customer leave?")
    c1, c2, c3 = st.columns(3)
    tenure = c1.number_input("Tenure (months)", 0, 120, 3)
    monthly = c1.number_input("Monthly charges", 1.0, 1000.0, 150.0)
    total = c2.number_input("Total charges", 0.0, 100000.0, 450.0)
    contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = c3.selectbox("Payment method", ["Electronic Check", "Credit Card", "Bank Transfer"])
    paperless = c3.selectbox("Paperless billing", ["Yes", "No"])
    senior = c3.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No")

    if st.button("Predict churn", type="primary"):
        res = call("POST", "/predict/churn", json={
            "Tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total, "Contract": contract,
            "PaymentMethod": payment, "PaperlessBilling": paperless, "SeniorCitizen": senior})
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability", f"{res['churn_probability']:.0%}")
        m2.metric("Risk band", res["risk_band"])
        m3.metric("Recommended action", res["action"])
        st.caption(f"Customers at or above {res['threshold']:.0%} get a retention offer "
                   "(threshold chosen to maximise campaign profit).")

# ---------------- House prices ----------------
with house_tab:
    st.subheader("What is this property worth?")
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Area (sq ft)", 200, 20000, 2500, step=50)
    beds = c1.number_input("Bedrooms", 0, 20, 3)
    baths = c2.number_input("Bathrooms", 0, 20, 2)
    age = c2.number_input("Age (years)", 0, 200, 10)
    location = c3.selectbox("Location", ["Rural", "Suburb", "City Center"])
    ptype = c3.selectbox("Property type", ["House", "Villa", "Apartment"])

    if st.button("Estimate price", type="primary"):
        res = call("POST", "/predict/house-price", json={
            "Area": area, "Bedrooms": beds, "Bathrooms": baths, "Age": age,
            "Location": location, "Property_Type": ptype})
        m1, m2 = st.columns(2)
        m1.metric("Estimated price", f"{res['predicted_price']:,.0f}")
        m2.metric("Price per sq ft", f"{res['price_per_sqft']:,.0f}")

# ---------------- Sales ----------------
with sales_tab:
    data = call("GET", "/sales/summary")
    k = data["kpis"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total revenue", f"{k['total_revenue']:,.0f}")
    m2.metric("Orders", k["orders"])
    m3.metric("Avg order value", f"{k['avg_order_value']:,.0f}")
    m4.metric("Repeat customers", k["repeat_customers"])

    c1, c2 = st.columns(2)
    prod = pd.DataFrame(data["by_product"]).set_index("Product")
    c1.write("**Revenue by product**")
    c1.bar_chart(prod["revenue"])
    reg = pd.DataFrame(data["by_region"]).set_index("Region")
    c2.write("**Revenue by region**")
    c2.bar_chart(reg["revenue"])

    weeks = st.slider("Weeks to forecast", 1, 12, 4)
    fc = call("GET", "/sales/forecast", params={"weeks": weeks})
    hist = pd.DataFrame(data["weekly"]).assign(type="actual").rename(columns={"revenue": "value"})
    fut = pd.DataFrame(fc["forecast"]).assign(type="forecast").rename(columns={"forecast": "value"})
    chart = pd.concat([hist[["week", "value", "type"]], fut[["week", "value", "type"]]])
    chart = chart.pivot_table(index="week", columns="type", values="value")
    st.write(f"**Weekly revenue and forecast** (method: {fc['method']}, backtest error ±{fc['backtest_mae']:,.0f})")
    st.line_chart(chart)
