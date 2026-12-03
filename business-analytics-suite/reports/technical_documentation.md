# Technical Documentation

## 1. Architecture

```
                 ┌──────────────────────────────────────────────┐
  data/raw/*.csv │  src/  (shared Python package)                │
  ─────────────▶ │  validation.py → features.py → *_model.py     │
                 │  train.py  (one command trains everything)    │
                 └───────────────┬──────────────────────────────┘
                                 │ models/*.joblib, reports/metrics.json
                                 ▼
                 ┌───────────────────────────┐   HTTP/JSON   ┌──────────────────────────┐
                 │ FastAPI  (deployment/api) │ ◀──────────── │ Streamlit (deployment/app)│
                 │ port 8000, /docs          │               │ port 8501, 3 tabs         │
                 └───────────────────────────┘               └──────────────────────────┘
                         both started by: docker compose up --build
```

**Design principles**

- **One source of truth for logic.** The notebook, `train.py`, the API and the tests all import the same `src/` functions, so there's no copy-pasted code to drift apart.
- **Pipelines, not loose steps.** Feature engineering and preprocessing live inside each scikit-learn `Pipeline`, so the API sends raw fields and gets the same transformations as training.
- **Honest evaluation.** Every reported score is out-of-fold (cross-validation) or backtested. Hyperparameter tuning happens inside each fold (nested CV).
- **Validate at the edges.** Raw data is checked by `src/validation.py`; API inputs are checked by Pydantic schemas, and invalid requests get HTTP 422.

## 2. Code structure

| Path | Responsibility |
|---|---|
| `src/config.py` | Paths, random seed, business assumptions (retention rate, discount) |
| `src/data_loader.py` | Read the three CSVs with correct types |
| `src/validation.py` | Schema, missing values, duplicates, categories, ranges, business rules |
| `src/features.py` | `ChurnFeatures` and `LocationInteractions` transformers |
| `src/churn_model.py` | Model comparison, nested-CV tuning, profit-based threshold, prediction |
| `src/house_model.py` | Model comparison, interaction model, coefficient table, prediction |
| `src/sales_analysis.py` | KPIs, breakdowns, price consistency, weekly series, trend test, backtest, forecast |
| `src/train.py` | End-to-end training run; writes models and `reports/metrics.json` |
| `deployment/api/main.py` | FastAPI service |
| `deployment/app/streamlit_app.py` | Web frontend calling the API |
| `tests/` | 12 pytest tests (data, models, API) |

## 3. Methodology

### 3.1 Churn (binary classification)

- **Features:** 7 raw columns + 5 engineered (`IsNewCustomer`, `AvgMonthlySpend`, `ChargePerTenure`, `ContractMonths`, `AutoPay`), then `StandardScaler` + `OneHotEncoder`.
- **Imbalance (10.6% churn):** `class_weight="balanced"`; models judged by recall, PR-AUC and ROC-AUC, not accuracy.
- **Candidates:** Logistic Regression, Random Forest, Gradient Boosting, compared with 5-fold stratified CV.
- **Tuning:** Random Forest grid (n_estimators, max_depth, min_samples_leaf) with `GridSearchCV` (3-fold, PR-AUC) nested inside the 5-fold outer CV.
- **Threshold:** chosen by maximising campaign net benefit
  `saved = caught churners × monthly bill × 12 × 30%`, `cost = contacted × monthly bill × 10% × 3`.

### 3.2 House prices (regression)

- **Candidates:** Linear, Ridge, Random Forest, Gradient Boosting (one-hot encoded inputs), and the **Location-Interaction Linear** model.
- **Interaction features:** for each location L: `is_L`, `Area×is_L`, `Bedrooms×is_L`, `Bathrooms×is_L`, `Age×is_L` (15 features, no global intercept). This lets every location have its own price per unit, which matches the multiplicative effect seen in EDA.
- **Selection:** lowest out-of-fold RMSE.

### 3.3 Sales (analytics + forecasting)

- Weekly revenue (Monday to Sunday); the incomplete final week is dropped.
- Trend: linear regression slope with p-value.
- Forecasters: naive, 4-week moving average, historical mean, linear trend.
- **Rolling-origin backtest** from week 7 onwards; the method with the lowest MAE is used, and its MAE becomes the forecast range.

## 4. Results

| Module | Model | Result (out-of-fold / backtest) |
|---|---|---|
| Churn | Logistic Regression | ROC-AUC 0.991, PR-AUC 0.925, F1 0.819 |
| Churn | Random Forest | ROC-AUC 0.992, PR-AUC 0.938, F1 0.845 |
| Churn | Gradient Boosting | ROC-AUC 0.986, PR-AUC 0.909, F1 0.883 |
| Churn | **Tuned RF @ threshold 0.25** | **Recall 1.00**, precision 0.65, ROC-AUC 0.990, net benefit ≈ 21,900 |
| House | Linear Regression | MAPE 13.4%, R² 0.950 |
| House | Random Forest | MAPE 7.9%, R² 0.977 |
| House | Gradient Boosting | MAPE 4.7%, R² 0.989 |
| House | **Location-Interaction Linear** | **MAE 0, R² 1.000** (exact formula recovered) |
| Sales | **Historical mean** | Backtest MAE ≈ 245,000 (31.9% MAPE), beats moving average, trend and naive |

**Recovered house pricing formula:**
`Price = (5,000·Area + 1,000,000·Bedrooms + 500,000·Bathrooms − 50,000·Age) × {Rural 1.0, Suburb 1.5, City Center 2.0}`; property type has no effect.

## 5. Testing

`pytest -q` runs 12 tests:

- **Data:** raw files pass validation; validation catches bad categories, negative values, duplicate IDs and wrong totals.
- **Models:** risky new customers score higher than loyal ones; bigger, city-centre and newer properties cost more; the house model has R² > 0.95; forecasts have the right shape and non-negative ranges.
- **API:** health check, both prediction endpoints, sales endpoints, and rejection of invalid input (HTTP 422).

## 6. How to run

```bash
pip install -r requirements.txt
python -m src.train                      # validate, train, save models + metrics
pytest -q                                # 12 tests
uvicorn deployment.api.main:app --reload # API on :8000
streamlit run deployment/app/streamlit_app.py   # app on :8501
# or everything at once:
docker compose up --build
```

## 7. Limitations

- Small samples: 53 churners, 300 properties, 14 weeks of sales.
- The data contains exact, synthetic patterns (churn ≈ tenure rule, deterministic house prices). Real data will be noisier, so expect lower scores.
- Business assumptions (30% retention success, 10% discount) are placeholders until an A/B test measures them.
