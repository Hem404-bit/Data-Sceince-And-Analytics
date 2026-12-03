"""House prices: model comparison, the interaction model, and prediction."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import HOUSE_MODEL_PATH, RANDOM_STATE
from src.features import LocationInteractions

RAW_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Age", "Location", "Property_Type"]
NUMERIC = ["Area", "Bedrooms", "Bathrooms", "Age"]
CATEGORICAL = ["Location", "Property_Type"]

CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def _plain_preprocessor():
    return ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def candidate_models() -> dict:
    return {
        "Linear Regression": Pipeline([("pre", _plain_preprocessor()), ("model", LinearRegression())]),
        "Ridge": Pipeline([("pre", _plain_preprocessor()), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("pre", _plain_preprocessor()),
                                   ("model", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE))]),
        "Gradient Boosting": Pipeline([("pre", _plain_preprocessor()),
                                       ("model", GradientBoostingRegressor(random_state=RANDOM_STATE))]),
        "Location-Interaction Linear": interaction_model(),
    }


def interaction_model() -> Pipeline:
    """Linear model on feature x location terms (no global intercept: each location gets its own)."""
    return Pipeline([("interactions", LocationInteractions()),
                     ("model", LinearRegression(fit_intercept=False))])


def regression_metrics(y_true, pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
        "mae": float(mean_absolute_error(y_true, pred)),
        "mape": float(mean_absolute_percentage_error(y_true, pred)),
        "r2": float(r2_score(y_true, pred)),
    }


def compare_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    rows, oof = [], {}
    for name, model in candidate_models().items():
        pred = cross_val_predict(model, X, y, cv=CV)
        oof[name] = pred
        rows.append({"model": name, **regression_metrics(y, pred)})
    table = pd.DataFrame(rows).set_index("model")
    return table, oof


def coefficient_table(model: Pipeline) -> pd.DataFrame:
    """Price effect of each feature in each location, read straight from the interaction model."""
    names = model.named_steps["interactions"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["model"].coef_, index=names)
    rows = []
    for loc in ["Rural", "Suburb", "City Center"]:
        rows.append({"Location": loc, "Base": coefs[f"is_{loc}"],
                     "Per sq ft": coefs[f"Area_x_{loc}"], "Per bedroom": coefs[f"Bedrooms_x_{loc}"],
                     "Per bathroom": coefs[f"Bathrooms_x_{loc}"], "Per year of age": coefs[f"Age_x_{loc}"]})
    return pd.DataFrame(rows).set_index("Location").round(0)


def save_bundle(model, metrics, path=HOUSE_MODEL_PATH):
    joblib.dump({"model": model, "metrics": metrics, "features": RAW_FEATURES}, path)


def load_bundle(path=HOUSE_MODEL_PATH) -> dict:
    return joblib.load(path)


def predict(bundle: dict, records: list[dict]) -> list[dict]:
    X = pd.DataFrame(records)[RAW_FEATURES]
    preds = bundle["model"].predict(X)
    mae = bundle["metrics"].get("mae", 0.0)
    return [{"predicted_price": round(float(p), 0),
             "price_per_sqft": round(float(p) / float(a), 0),
             "likely_range": [round(float(p) - mae, 0), round(float(p) + mae, 0)]}
            for p, a in zip(preds, X["Area"])]
