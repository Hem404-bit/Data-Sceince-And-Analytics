"""Train and save everything in one go:  python -m src.train

1. Validate all three datasets
2. Churn: compare models, tune, choose the business threshold, save
3. House prices: compare models, save the best
4. Sales: backtest forecasters
5. Write reports/metrics.json
"""
import json
import time
import warnings

from src import churn_model, house_model, sales_analysis
from src.config import CHURN_MODEL_PATH, HOUSE_MODEL_PATH, METRICS_PATH
from src.data_loader import load_churn, load_houses, load_sales
from src.validation import quality_report, validate_churn, validate_houses, validate_sales

warnings.filterwarnings("ignore")


def main() -> dict:
    start = time.time()
    churn_df, house_df, sales_df = load_churn(), load_houses(), load_sales()

    # 1. Data quality
    quality = [quality_report("customer_churn", churn_df, validate_churn(churn_df)),
               quality_report("house_prices", house_df, validate_houses(house_df)),
               quality_report("sales_data", sales_df, validate_sales(sales_df))]
    for q in quality:
        print(f"[quality] {q['dataset']}: {q['status']} {q['issues'] or ''}")
        if q["status"] != "PASS":
            raise ValueError(f"Data quality failed for {q['dataset']}: {q['issues']}")

    # 2. Churn
    Xc, yc = churn_df[churn_model.RAW_FEATURES], churn_df["Churn"]
    churn_cmp, _ = churn_model.compare_models(Xc, yc)
    print("[churn] model comparison\n", churn_cmp)
    model, params, oof = churn_model.tune_random_forest(Xc, yc)
    threshold, _ = churn_model.best_threshold(yc, oof, churn_df["MonthlyCharges"])
    churn_metrics = {k: round(v, 4) for k, v in churn_model.classification_metrics(yc, oof, threshold).items()}
    churn_metrics["threshold"] = threshold
    churn_metrics["best_params"] = {k.replace("model__", ""): v for k, v in params.items()}
    churn_metrics["campaign"] = churn_model.campaign_value(yc, oof, churn_df["MonthlyCharges"], threshold)
    churn_model.save_bundle(model, threshold, churn_metrics)
    print(f"[churn] tuned RF saved -> {CHURN_MODEL_PATH.name} (threshold {threshold})")

    # 3. House prices
    Xh, yh = house_df[house_model.RAW_FEATURES], house_df["Price"]
    house_cmp, _ = house_model.compare_models(Xh, yh)
    print("[house] model comparison\n", house_cmp.round(3))
    best_name = house_cmp["rmse"].idxmin()
    best = house_model.candidate_models()[best_name].fit(Xh, yh)
    house_metrics = {k: round(v, 4) for k, v in house_cmp.loc[best_name].items()}
    house_metrics["model"] = best_name
    house_model.save_bundle(best, house_metrics)
    print(f"[house] {best_name} saved -> {HOUSE_MODEL_PATH.name}")

    # 4. Sales
    weekly = sales_analysis.weekly_revenue(sales_df)
    bt = sales_analysis.backtest_summary(sales_analysis.backtest(weekly))
    sales_metrics = {"kpis": sales_analysis.kpis(sales_df), "trend": sales_analysis.trend_test(weekly),
                     "best_forecaster": bt.index[0], "backtest": bt.round(4).to_dict(orient="index")}
    print("[sales] backtest\n", bt.round(3))

    metrics = {"data_quality": quality,
               "churn": {"comparison": churn_cmp.to_dict(orient="index"), "final": churn_metrics},
               "house": {"comparison": house_cmp.round(4).to_dict(orient="index"), "final": house_metrics},
               "sales": sales_metrics}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"Done in {time.time() - start:.0f}s. Metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    main()
