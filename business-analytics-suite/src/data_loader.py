"""Load the three raw datasets with the correct types."""
import pandas as pd

from src.config import CHURN_FILE, HOUSE_FILE, SALES_FILE


def load_churn(path=CHURN_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def load_houses(path=HOUSE_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def load_sales(path=SALES_FILE) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"])
