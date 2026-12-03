"""Sales analytics: KPIs, breakdowns, weekly revenue and a backtested forecast."""
import numpy as np
import pandas as pd
from scipy.stats import linregress


def kpis(df: pd.DataFrame) -> dict:
    return {
        "total_revenue": float(df["Total_Sales"].sum()),
        "orders": int(len(df)),
        "units_sold": int(df["Quantity"].sum()),
        "avg_order_value": float(df["Total_Sales"].mean()),
        "unique_customers": int(df["Customer_ID"].nunique()),
        "repeat_customers": int((df["Customer_ID"].value_counts() > 1).sum()),
        "date_from": df["Date"].min().strftime("%Y-%m-%d"),
        "date_to": df["Date"].max().strftime("%Y-%m-%d"),
    }


def breakdown(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = df.groupby(by).agg(orders=("Total_Sales", "size"), units=("Quantity", "sum"),
                             revenue=("Total_Sales", "sum"), avg_order=("Total_Sales", "mean"),
                             avg_price=("Price", "mean"))
    out["revenue_share"] = out["revenue"] / out["revenue"].sum()
    return out.sort_values("revenue", ascending=False)


def price_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Spread of unit prices per product. A huge spread means prices aren't controlled
    (or product variants are mixed together), which matters for pricing decisions."""
    out = df.groupby("Product")["Price"].agg(["min", "median", "max", "std", "mean"])
    out["coef_of_variation"] = out["std"] / out["mean"]
    return out.drop(columns="mean").sort_values("coef_of_variation", ascending=False)


def weekly_revenue(df: pd.DataFrame, drop_partial: bool = True) -> pd.Series:
    """Revenue per week (Monday to Sunday). The last week is dropped if it isn't complete."""
    s = df.set_index("Date")["Total_Sales"].resample("W-SUN").sum()
    if drop_partial:
        last_day = df["Date"].max()
        if last_day.dayofweek != 6:          # data doesn't end on a Sunday
            s = s.iloc[:-1]
    return s


def trend_test(weekly: pd.Series) -> dict:
    r = linregress(np.arange(len(weekly)), weekly.values)
    return {"slope_per_week": float(r.slope), "p_value": float(r.pvalue),
            "significant": bool(r.pvalue < 0.05)}


FORECASTERS = {
    "Naive (last week)": lambda hist: hist.iloc[-1],
    "Moving average (4 weeks)": lambda hist: hist.iloc[-4:].mean(),
    "Historical mean": lambda hist: hist.mean(),
    "Linear trend": lambda hist: np.polyval(np.polyfit(np.arange(len(hist)), hist.values, 1), len(hist)),
}


def backtest(weekly: pd.Series, min_history: int = 6) -> pd.DataFrame:
    """Rolling-origin backtest: forecast each week using only the weeks before it."""
    rows = []
    for i in range(min_history, len(weekly)):
        hist, actual = weekly.iloc[:i], weekly.iloc[i]
        for name, f in FORECASTERS.items():
            rows.append({"week": weekly.index[i], "method": name, "actual": actual, "forecast": float(f(hist))})
    bt = pd.DataFrame(rows)
    bt["abs_error"] = (bt["actual"] - bt["forecast"]).abs()
    return bt


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    out = bt.groupby("method").agg(mae=("abs_error", "mean"))
    out["mape"] = bt.assign(ape=bt["abs_error"] / bt["actual"]).groupby("method")["ape"].mean()
    return out.sort_values("mae")


def forecast(weekly: pd.Series, method: str, weeks: int = 4, mae: float | None = None) -> pd.DataFrame:
    """Forecast the next weeks with the chosen method; the range uses the backtest error."""
    hist = weekly.copy()
    rows = []
    for _ in range(weeks):
        value = float(FORECASTERS[method](hist))
        next_week = hist.index[-1] + pd.Timedelta(weeks=1)
        rows.append({"week": next_week, "forecast": value,
                     "low": max(value - (mae or 0), 0), "high": value + (mae or 0)})
        hist = pd.concat([hist, pd.Series([value], index=[next_week])])
    return pd.DataFrame(rows)
