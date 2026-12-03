"""Feature engineering transformers. They live in a module (not the notebook) so saved
models can be loaded by the API."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}
LOCATIONS = ["Rural", "Suburb", "City Center"]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds business features to the raw churn columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        tenure = X["Tenure"].clip(lower=1)
        X["IsNewCustomer"] = (X["Tenure"] <= 12).astype(int)          # first-year customer
        X["AvgMonthlySpend"] = X["TotalCharges"] / tenure                 # what they actually paid per month
        X["ChargePerTenure"] = X["MonthlyCharges"] / tenure               # high bill for a new customer = risk
        X["ContractMonths"] = X["Contract"].map(CONTRACT_MONTHS).fillna(1)
        X["AutoPay"] = X["PaymentMethod"].isin(["Credit Card", "Bank Transfer"]).astype(int)
        return X


class LocationInteractions(BaseEstimator, TransformerMixin):
    """Creates one copy of every numeric feature per location (feature x location flag).

    Lets a linear model learn a different price per square foot, bedroom, bathroom and
    year of age in each location, i.e. location acts as a price multiplier."""

    numeric = ["Area", "Bedrooms", "Bathrooms", "Age"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for loc in LOCATIONS:
            flag = (X["Location"] == loc).astype(float)
            out[f"is_{loc}"] = flag
            for col in self.numeric:
                out[f"{col}_x_{loc}"] = X[col].astype(float) * flag
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        names = []
        for loc in LOCATIONS:
            names.append(f"is_{loc}")
            names += [f"{c}_x_{loc}" for c in self.numeric]
        return np.array(names, dtype=object)
