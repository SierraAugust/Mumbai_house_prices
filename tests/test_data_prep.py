"""
test_data_prep.py
-----------------
Unit tests for data_prep.py functions.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data_prep import (
    normalize_price_to_lakhs,
    cast_numeric_cols,
    build_preprocessor,
    get_X_y,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    TARGET_COL,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_sample_df(n=10):
    """Return a minimal valid DataFrame matching our schema.

    Notes:
    - price_unit uses "Cr" / "L" (as in the real CSV, not "Crores"/"Lakhs")
    - age is categorical: "New" | "Resale" | "Unknown"
    - locality is present but not a model feature
    """
    return pd.DataFrame({
        "bhk":        [2, 3, 1, 4, 2, 3, 2, 1, 5, 3],
        "type":       ["Apartment"] * 5 + ["Villa"] * 5,
        "locality":   ["Bandra", "Andheri", "Dadar", "Juhu", "Worli",
                        "Bandra", "Powai", "Kurla", "Goregaon", "Malad"],
        "area":       [850, 1200, 600, 2000, 750, 1500, 950, 500, 3000, 1100],
        "price":      [85, 1.5, 45, 2.5, 65, 1.8, 90, 35, 3.5, 70],
        "price_unit": ["L", "Cr", "L", "Cr", "L",
                        "Cr", "L", "L", "Cr", "L"],
        "region":     ["Western", "Western", "Central", "Western", "Southern",
                        "Western", "Central", "Central", "Western", "Western"],
        "status":     ["Ready to move"] * 5 + ["Under Construction"] * 5,
        "age":        ["New", "Resale", "Unknown", "New", "Resale",
                        "New", "Resale", "Unknown", "New", "Resale"],
    })


# ── normalize_price_to_lakhs ──────────────────────────────────────────────────

class TestNormalizePriceToLakhs:
    def test_lakhs_unchanged(self):
        """'L' price_unit should not change the price value."""
        df = pd.DataFrame({"price": [50.0], "price_unit": ["L"]})
        result = normalize_price_to_lakhs(df)
        assert result["price_lakhs"].iloc[0] == pytest.approx(50.0)

    def test_crores_multiplied_by_100(self):
        """'Cr' price_unit should multiply price by 100."""
        df = pd.DataFrame({"price": [2.0], "price_unit": ["Cr"]})
        result = normalize_price_to_lakhs(df)
        assert result["price_lakhs"].iloc[0] == pytest.approx(200.0)

    def test_case_insensitive_cr(self):
        """Lowercase 'cr' should also be treated as Crores."""
        df = pd.DataFrame({"price": [1.5], "price_unit": ["cr"]})
        result = normalize_price_to_lakhs(df)
        assert result["price_lakhs"].iloc[0] == pytest.approx(150.0)

    def test_full_word_crore_still_works(self):
        """Full word 'crore' should also be treated as Crores (startswith 'cr')."""
        df = pd.DataFrame({"price": [1.0], "price_unit": ["crore"]})
        result = normalize_price_to_lakhs(df)
        assert result["price_lakhs"].iloc[0] == pytest.approx(100.0)

    def test_unknown_unit_defaults_to_lakhs(self):
        """Unknown price_unit defaults to Lakhs (factor 1)."""
        df = pd.DataFrame({"price": [30.0], "price_unit": ["unknown"]})
        result = normalize_price_to_lakhs(df)
        assert result["price_lakhs"].iloc[0] == pytest.approx(30.0)

    def test_non_numeric_price_coerced_to_nan(self):
        df = pd.DataFrame({"price": ["abc"], "price_unit": ["L"]})
        result = normalize_price_to_lakhs(df)
        assert pd.isna(result["price_lakhs"].iloc[0])

    def test_mixed_units(self):
        """Sample data: 'Cr' rows should be multiplied by 100."""
        df = make_sample_df()
        result = normalize_price_to_lakhs(df)
        # Row 1: 1.5 Cr → 150 Lakhs
        assert result["price_lakhs"].iloc[1] == pytest.approx(150.0)
        # Row 0: 85 L → 85 Lakhs
        assert result["price_lakhs"].iloc[0] == pytest.approx(85.0)


# ── cast_numeric_cols ─────────────────────────────────────────────────────────

class TestCastNumericCols:
    """cast_numeric_cols only touches NUMERIC_COLS = ['bhk', 'area'].
    'age' is now categorical, so it is not cast here.
    """

    def test_valid_numeric_cols_cast(self):
        df = pd.DataFrame({"bhk": ["3"], "area": ["1200"]})
        result = cast_numeric_cols(df)
        assert result["bhk"].dtype in [np.float64, np.int64, float]

    def test_invalid_values_become_nan(self):
        df = pd.DataFrame({"bhk": ["abc"], "area": [None]})
        result = cast_numeric_cols(df)
        assert pd.isna(result["bhk"].iloc[0])
        assert pd.isna(result["area"].iloc[0])

    def test_does_not_modify_original(self):
        df = pd.DataFrame({"bhk": [3], "area": [1000]})
        original_bhk = df["bhk"].iloc[0]
        cast_numeric_cols(df)
        assert df["bhk"].iloc[0] == original_bhk  # original untouched

    def test_age_column_not_cast(self):
        """age is categorical; cast_numeric_cols must leave it unchanged."""
        df = pd.DataFrame({"bhk": [2], "area": [800], "age": ["Resale"]})
        result = cast_numeric_cols(df)
        assert result["age"].iloc[0] == "Resale"  # still a string


# ── build_preprocessor ────────────────────────────────────────────────────────

class TestBuildPreprocessor:
    def test_returns_column_transformer(self):
        from sklearn.compose import ColumnTransformer
        preprocessor = build_preprocessor()
        assert isinstance(preprocessor, ColumnTransformer)

    def test_fits_and_transforms(self):
        df = make_sample_df()
        df = cast_numeric_cols(df)
        X = df[NUMERIC_COLS + CATEGORICAL_COLS]
        preprocessor = build_preprocessor()
        Xt = preprocessor.fit_transform(X)
        assert Xt.shape[0] == len(df)
        assert Xt.shape[1] > len(NUMERIC_COLS)  # OHE adds columns

    def test_handles_missing_numeric(self):
        df = make_sample_df()
        df = cast_numeric_cols(df)
        df.loc[0, "bhk"] = np.nan
        X = df[NUMERIC_COLS + CATEGORICAL_COLS]
        preprocessor = build_preprocessor()
        Xt = preprocessor.fit_transform(X)
        assert not np.isnan(Xt).any()  # imputed, no NaN in output

    def test_handles_unseen_categories(self):
        df_train = make_sample_df()
        df_train = cast_numeric_cols(df_train)
        X_train = df_train[NUMERIC_COLS + CATEGORICAL_COLS]

        df_test = df_train.copy()
        df_test.loc[0, "type"] = "PentHouse_UNSEEN"
        X_test = df_test[NUMERIC_COLS + CATEGORICAL_COLS]

        preprocessor = build_preprocessor()
        preprocessor.fit(X_train)
        Xt = preprocessor.transform(X_test)  # should not raise
        assert Xt is not None


# ── get_X_y ───────────────────────────────────────────────────────────────────

class TestGetXy:
    def test_correct_shapes(self):
        df = make_sample_df()
        df = normalize_price_to_lakhs(df)
        df = cast_numeric_cols(df)
        X, y = get_X_y(df)
        assert list(X.columns) == NUMERIC_COLS + CATEGORICAL_COLS
        assert len(y) == len(df)

    def test_target_is_price_lakhs(self):
        df = make_sample_df()
        df = normalize_price_to_lakhs(df)
        _, y = get_X_y(df)
        assert y.name == TARGET_COL
