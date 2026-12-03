"""Customer churn: model comparison, tuning, business threshold and prediction."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CHURN_MODEL_PATH, DISCOUNT_MONTHS, DISCOUNT_RATE, RANDOM_STATE,
                        RETENTION_SUCCESS_RATE, REVENUE_HORIZON_MONTHS)
from src.features import ChurnFeatures

RAW_FEATURES = ["Tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaymentMethod",
                "PaperlessBilling", "SeniorCitizen"]
NUMERIC = ["Tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "IsNewCustomer",
           "AvgMonthlySpend", "ChargePerTenure", "ContractMonths", "AutoPay"]
CATEGORICAL = ["Contract", "PaymentMethod", "PaperlessBilling"]

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])
    return Pipeline([("features", ChurnFeatures()), ("preprocess", pre), ("model", model)])


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def classification_metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def compare_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold scores for every candidate (each customer scored by a model that never saw it)."""
    rows, oof = [], {}
    for name, model in candidate_models().items():
        proba = cross_val_predict(build_pipeline(model), X, y, cv=CV, method="predict_proba")[:, 1]
        oof[name] = proba
        rows.append({"model": name, **classification_metrics(y, proba)})
    return pd.DataFrame(rows).set_index("model").round(3), oof


def tune_random_forest(X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, dict, np.ndarray]:
    """Grid search inside cross-validation; returns the refit model, best params and honest OOF probabilities."""
    grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 5, None],
        "model__min_samples_leaf": [1, 3, 5],
    }
    search = GridSearchCV(
        build_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        grid, scoring="average_precision", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1)
    oof = cross_val_predict(search, X, y, cv=CV, method="predict_proba")[:, 1]   # nested CV
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, oof


def campaign_value(y_true, proba, monthly_charges, threshold) -> dict:
    """Money view of a retention campaign that contacts everyone above the threshold."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(proba) >= threshold
    monthly = np.asarray(monthly_charges, dtype=float)
    saved = monthly[flagged & y_true].sum() * REVENUE_HORIZON_MONTHS * RETENTION_SUCCESS_RATE
    cost = monthly[flagged].sum() * DISCOUNT_RATE * DISCOUNT_MONTHS
    return {"threshold": threshold, "contacted": int(flagged.sum()),
            "churners_caught": int((flagged & y_true).sum()), "churners_missed": int((~flagged & y_true).sum()),
            "revenue_saved": round(saved, 2), "campaign_cost": round(cost, 2), "net_benefit": round(saved - cost, 2)}


def best_threshold(y_true, proba, monthly_charges) -> tuple[float, pd.DataFrame]:
    table = pd.DataFrame([campaign_value(y_true, proba, monthly_charges, t)
                          for t in np.round(np.arange(0.05, 0.96, 0.05), 2)])
    best = table.loc[table["net_benefit"].idxmax(), "threshold"]
    return float(best), table


def save_bundle(model, threshold, metrics, path=CHURN_MODEL_PATH):
    joblib.dump({"model": model, "threshold": threshold, "metrics": metrics,
                 "features": RAW_FEATURES}, path)


def load_bundle(path=CHURN_MODEL_PATH) -> dict:
    return joblib.load(path)


def risk_band(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def predict(bundle: dict, records: list[dict]) -> list[dict]:
    X = pd.DataFrame(records)[RAW_FEATURES]
    proba = bundle["model"].predict_proba(X)[:, 1]
    return [{"churn_probability": round(float(p), 4),
             "will_churn": bool(p >= bundle["threshold"]),
             "risk_band": risk_band(p),
             "action": "Send retention offer" if p >= bundle["threshold"] else "No action needed"}
            for p in proba]
