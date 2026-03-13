"""
data_prep.py
------------
Data loading, cleaning, and preprocessing for Mumbai housing price prediction.

Columns expected: bhk, type, locality, area, price, price_unit, region, status, age
Target: price normalized to Lakhs.

Notes on cardinality:
- 'locality' has ~9,800 unique values — too wide for OHE; dropped from features.
- 'region'   has ~228 unique values  — capped to TOP_N_REGIONS most frequent.
- 'age'      is categorical: "New" | "Resale" | "Unknown"
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# locality excluded: too high-cardinality (9,782 unique values) for OHE in OLS.
# Use region (capped) as the geographic signal instead.
TOP_N_REGIONS = 30          # keep the 30 most frequent regions; rest → "Other"

NUMERIC_COLS = ["bhk", "area"]
CATEGORICAL_COLS = ["type", "region", "status", "age"]
TARGET_COL = "price_lakhs"

# Populated by load_and_clean so the preprocessor & API know valid values
_region_top_n: list = []


def normalize_price_to_lakhs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize price to a single unit (Lakhs).
    - price_unit contains "crore"/"Crore"/"Cr"/"cr" → multiply price by 100
    - price_unit contains "lakh"/"Lakh"/"L"/"l"    → multiply price by 1
    Returns df with a new column 'price_lakhs'.
    """
    df = df.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    def unit_factor(u):
        if isinstance(u, str):
            s = u.strip().lower()
            # Matches: "Cr", "cr", "crore", "crores", "CR"
            if s in ("cr", "crore", "crores") or s.startswith("cr"):
                return 100.0
            # Matches: "L", "l", "lakh", "lakhs", "lacs"
            # (anything else defaults to Lakhs too)
        return 1.0  # default: Lakhs

    df["unit_factor"] = df["price_unit"].apply(unit_factor)
    df[TARGET_COL] = df["price"] * df["unit_factor"]
    return df


def cap_region(df: pd.DataFrame, top_n: int = TOP_N_REGIONS) -> pd.DataFrame:
    """
    Replace rare region values with 'Other', keeping only the top_n most frequent.
    Stores the kept region list in the module-level _region_top_n for metadata export.
    """
    global _region_top_n
    df = df.copy()
    top_regions = df["region"].value_counts().nlargest(top_n).index.tolist()
    _region_top_n = top_regions
    df["region"] = df["region"].where(df["region"].isin(top_regions), other="Other")
    return df


def cast_numeric_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Cast bhk, area to numeric; coerce errors to NaN."""
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    Load CSV, normalize price, cap region cardinality, cast numeric columns.
    Returns cleaned DataFrame with 'price_lakhs' target column.
    """
    df = pd.read_csv(csv_path)

    # Validate expected columns exist (locality allowed but not used as feature)
    required = set(NUMERIC_COLS + CATEGORICAL_COLS + ["price", "price_unit"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")

    df = normalize_price_to_lakhs(df)
    df = cap_region(df)
    df = cast_numeric_cols(df)

    # Drop rows where target is null
    df = df.dropna(subset=[TARGET_COL])

    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
    - Imputes (median) numeric columns
    - Imputes (most_frequent) + one-hot encodes categorical columns
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_COLS),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ])

    return preprocessor


def get_X_y(df: pd.DataFrame):
    """Split DataFrame into features X and target y."""
    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()
    return X, y
