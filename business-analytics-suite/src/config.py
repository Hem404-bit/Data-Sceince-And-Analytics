"""Central paths and settings, so every module and the API use the same locations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CHURN_FILE = DATA_RAW / "customer_churn.csv"
HOUSE_FILE = DATA_RAW / "house_prices.csv"
SALES_FILE = DATA_RAW / "sales_data.csv"

CHURN_MODEL_PATH = MODELS_DIR / "churn_model.joblib"
HOUSE_MODEL_PATH = MODELS_DIR / "house_price_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

RANDOM_STATE = 42

# Business assumptions for the churn retention campaign (change to match real data)
RETENTION_SUCCESS_RATE = 0.30   # share of contacted real churners who stay
DISCOUNT_RATE = 0.10            # discount offered to every contacted customer
DISCOUNT_MONTHS = 3             # how long the discount lasts
REVENUE_HORIZON_MONTHS = 12     # months of revenue lost when a customer churns

for _d in (DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
