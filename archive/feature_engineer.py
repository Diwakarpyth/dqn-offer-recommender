"""
FeatureEngineer: clean, encode, scale, and produce fixed-size state vectors.
Provides transform_chunk(df) -> (X, y_info) for use in training loop.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from typing import Tuple

class FeatureEngineer:
    def __init__(self):
        # create OneHotEncoder in a backward/forward compatible way to avoid FutureWarning
        # sklearn >= 1.2 uses `sparse_output`; older versions use `sparse`
        try:
            # prefer new param when available
            self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            # fallback for older sklearn
            self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

        self.num_scaler = StandardScaler()
        self._fitted = False

    def fit_on_reference(self, customers: pd.DataFrame, offers: pd.DataFrame):
        # fit encoders/scalers using reference tables
        # derive AGE from DATEOFBIRTH (in years); tolerate missing/invalid dates
        if "DATEOFBIRTH" in customers.columns:
            dob = pd.to_datetime(customers["DATEOFBIRTH"], errors="coerce")
        else:
            dob = pd.Series(pd.NaT, index=customers.index)
        today = pd.Timestamp.now().normalize()
        age_years = (today - dob).dt.days / 365.25
        customers["AGE"] = age_years.where(age_years >= 0, np.nan).astype(float)
        num_cols = customers[["AGE"]].fillna(customers["AGE"].median()).values
        self.num_scaler.fit(num_cols)
        cat_vals = customers[["CUSTOMER_SEGMENT"]].fillna("UNK").values
        self.cat_encoder.fit(cat_vals)
        self._fitted = True

    def week_seasonality(self, week_nbr: int) -> Tuple[float, float]:
        # cyclical transform for weekly seasonality (week_nbr range ~1-52)
        sin = np.sin(2 * np.pi * (week_nbr / 52.0))
        cos = np.cos(2 * np.pi * (week_nbr / 52.0))
        return float(sin), float(cos)

    def transform_row_to_state(self, row: pd.Series) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureEngineer.fit_on_reference must be called first")
        # numerical
        age = np.array([[row.get("AGE", np.nan)]])
        age_s = self.num_scaler.transform(age)[0,0]
        income = (row.get("INCOME_BRACKET", 0) or 0) / 100000.0
        hh = float(row.get("HOUSEHOLD_SIZE", 1) or 1)
        # categorical one-hot for segment
        seg = np.array([[row.get("CUSTOMER_SEGMENT", "UNK")]])
        seg_ohe = self.cat_encoder.transform(seg)[0]
        # seasonality
        w = int(row.get("week_nbr", 1) or 1)
        s1, s2 = self.week_seasonality(w)
        # offer features (simple): value normalized
        offer_val = float(row.get("OFFER_VALUE", 0.0) or 0.0) / 100.0
        # build vector
        vec = np.concatenate([[age_s, income, hh, offer_val, s1, s2], seg_ohe.astype(float)])
        return vec.astype(np.float32)

    def transform_chunk(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Given merged chunk, return X (states) and y_info (raw engagement flags).
        y_info kept for reward calculation by environment.
        """
        X_list = []
        y_list = []
        for _, row in df.iterrows():
            X_list.append(self.transform_row_to_state(row))
            y_list.append([
                int(row.get("VIEWED_FLAG", 0) or 0),
                int(row.get("CLICKED_FLAG", 0) or 0),
                int(row.get("SEND2CARD_FLAG", 0) or 0),
                int(row.get("REDEEMED_FLAG", 0) or 0),
                int(row.get("Offer_Pool_id"))
            ])
        return np.vstack(X_list), np.array(y_list, dtype=np.int32)