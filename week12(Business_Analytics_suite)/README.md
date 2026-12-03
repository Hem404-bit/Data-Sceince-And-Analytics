# Business Analytics Suite: Week 12 Capstone

One end-to-end data science platform that answers three business questions on three datasets and serves the answers through a REST API and a web app.

| Module | Business question | Dataset | Approach |
|---|---|---|---|
| **Churn** | Which customers will leave, and who should get a retention offer? | `customer_churn.csv` (500 rows) | Classification, nested CV, profit-based threshold |
| **House prices** | What is a property worth? | `house_prices.csv` (300 rows) | Regression with location-interaction features |
| **Sales** | How are sales doing, and what revenue should we expect? | `sales_data.csv` (100 orders) | KPIs, trend test, backtested forecasting |

## Key results

- **Churn:** every churner left within the first **11 months**. The tuned Random Forest (threshold 0.25) catches **100%** of churners (ROC-AUC 0.99). The retention campaign is worth about **21,900 net** (81 contacted, 53 churners caught).
- **House prices:** the exact pricing rule was recovered (R² = 1.00):
  `Price = (5000·Area + 1,000,000·Bedrooms + 500,000·Bathrooms − 50,000·Age) × {Rural 1.0, Suburb 1.5, City Center 2.0}`. Property type has no effect.
- **Sales:** revenue was 12.37M from 100 orders. Weekly revenue is flat (trend p = 0.91), so the historical mean wins the backtest. The forecast is about **873k/week ± 245k**. There are no repeat customers, and unit prices are inconsistent.

### Model comparison (5-fold cross-validation)

| Churn model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.981 | 0.703 | 0.819 | 0.991 | 0.925 |
| Random Forest | 0.925 | 0.778 | 0.845 | 0.992 | 0.938 |
| Gradient Boosting | 0.925 | 0.845 | 0.883 | 0.986 | 0.909 |
| **Tuned RF @ 0.25 (final)** | **1.000** | 0.654 | 0.791 | 0.990 | 0.922 |

| House model | MAPE | R² |
|---|---|---|
| Linear Regression | 13.4% | 0.950 |
| Ridge | 13.2% | 0.950 |
| Random Forest | 7.9% | 0.977 |
| Gradient Boosting | 4.7% | 0.989 |
| **Location-Interaction Linear (final)** | **0.0%** | **1.000** |

## Project structure

```
business-analytics-suite/
├── README.md
├── capstone_project.ipynb        # full analysis, phases 1-6 (executed)
├── requirements.txt
├── docker-compose.yml
├── data/
│   ├── raw/                      # customer_churn.csv, house_prices.csv, sales_data.csv
│   └── data_dictionary.md
├── src/
│   ├── config.py                 # paths, random seed, campaign assumptions
│   ├── data_loader.py            # load the three datasets
│   ├── validation.py             # schema and data-quality checks
│   ├── features.py               # custom sklearn transformers
│   ├── churn_model.py            # compare, tune, threshold, predict
│   ├── house_model.py            # compare, interaction model, predict
│   ├── sales_analysis.py         # KPIs, trend test, backtest, forecast
│   └── train.py                  # trains everything, writes reports/metrics.json
├── models/                       # trained .joblib files (created by train.py)
├── deployment/
│   ├── api/main.py + Dockerfile  # FastAPI service
│   ├── app/streamlit_app.py + Dockerfile  # Streamlit web app
│   ├── requirements-api.txt
│   └── requirements-app.txt
├── tests/                        # 12 pytest tests (validation, models, API)
├── reports/
│   ├── technical_documentation.md
│   ├── business_report.pdf
│   ├── metrics.json
│   └── figures/                  # charts and app screenshots
└── presentation/
    └── capstone_presentation.pptx  # 12 slides
```

## How to run

### Option A: Docker (recommended)

```powershell
docker compose up --build
```

- Web app: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

The API image trains the models during the build, so no extra step is needed.

### Option B: local (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train          # trains models (~1 min), writes reports/metrics.json
pytest -q                    # 12 tests

# terminal 1
uvicorn deployment.api.main:app --reload --port 8000
# terminal 2
streamlit run deployment/app/streamlit_app.py
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model status |
| POST | `/predict/churn` | Churn probability, risk band, recommended action |
| POST | `/predict/house-price` | Predicted price, price per sq ft, likely range |
| GET | `/sales/summary` | KPIs and breakdowns by product and region |
| GET | `/sales/forecast?weeks=4` | Weekly revenue forecast |

Example request:

```json
POST /predict/churn
{"Tenure": 3, "MonthlyCharges": 150, "TotalCharges": 450,
 "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
 "PaperlessBilling": "Yes", "SeniorCitizen": 0}
```

## Screenshots

| Churn | House prices | Sales |
|---|---|---|
| ![](reports/figures/app_churn.png) | ![](reports/figures/app_house.png) | ![](reports/figures/app_sales.png) |

## Deliverables

- Technical documentation: [`reports/technical_documentation.md`](reports/technical_documentation.md)
- Business report: [`reports/business_report.pdf`](reports/business_report.pdf)
- Presentation: [`presentation/capstone_presentation.pptx`](presentation/capstone_presentation.pptx)
- Notebook: [`capstone_project.ipynb`](capstone_project.ipynb)

## Limitations

The datasets are small and synthetic, and the patterns are very clean, so real-world accuracy will be lower. Campaign economics rely on assumed rates (30% success, a 10% discount for 3 months), which should be validated with an A/B test. Sales covers only 14 weeks, so seasonality cannot be modelled.
