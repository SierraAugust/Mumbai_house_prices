"""
model_train.py
--------------
Train a baseline OLS linear regression model on Mumbai housing price data.
Saves the preprocessor and model artifacts to the models/ directory.

Usage:
    python src/model_train.py --data data/mumbai_housing.csv
"""

import argparse
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_prep import load_and_clean, build_preprocessor, get_X_y, CATEGORICAL_COLS, NUMERIC_COLS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "plots")


def compute_vif(X_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor for numeric features.
    Requires statsmodels.
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        vif_data = pd.DataFrame()
        vif_data["feature"] = X_df.columns
        vif_data["VIF"] = [
            variance_inflation_factor(X_df.values, i)
            for i in range(len(X_df.columns))
        ]
        return vif_data
    except ImportError:
        print("statsmodels not installed; skipping VIF computation.")
        return pd.DataFrame()


def plot_residuals(y_test, y_pred, output_dir: str):
    """Save residual plot and QQ-plot to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    residuals = y_test - y_pred

    # Residuals vs Fitted
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.4, edgecolors="k", linewidths=0.3)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Fitted Values (Lakhs)")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Fitted Values")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "residuals_vs_fitted.png"), dpi=100)
    plt.close(fig)

    # QQ-plot
    try:
        import scipy.stats as stats
        fig, ax = plt.subplots(figsize=(6, 6))
        (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
        ax.plot(osm, osr, "o", alpha=0.4)
        ax.plot(osm, slope * np.array(osm) + intercept, "r--")
        ax.set_title("QQ-Plot of Residuals")
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "qq_plot.png"), dpi=100)
        plt.close(fig)
    except ImportError:
        print("scipy not installed; skipping QQ-plot.")

    print(f"Diagnostic plots saved to {output_dir}")


def train(csv_path: str, use_ridge: bool = False, ridge_alpha: float = 1.0):
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load and prepare data
    df = load_and_clean(csv_path)
    X, y = get_X_y(df)

    print(f"Dataset: {len(df)} rows after cleaning.")
    print(f"Target (price_lakhs) stats:\n{y.describe()}\n")

    # Save column metadata for inference
    import data_prep as _dp
    metadata = {
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categorical_unique_values": {
            col: sorted(df[col].dropna().unique().tolist())
            for col in CATEGORICAL_COLS
        },
        "region_top_n": _dp._region_top_n,
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Build pipeline
    preprocessor = build_preprocessor()
    regressor = Ridge(alpha=ridge_alpha) if use_ridge else LinearRegression()

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])

    # Train
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("=" * 45)
    print(f"Model: {'Ridge (alpha=' + str(ridge_alpha) + ')' if use_ridge else 'OLS LinearRegression'}")
    print(f"  MAE  : {mae:.2f} Lakhs")
    print(f"  RMSE : {rmse:.2f} Lakhs")
    print(f"  R^2  : {r2:.4f}")
    print("=" * 45)

    # Cross-validation
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
    print(f"5-fold CV R^2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Save artifacts
    joblib.dump(pipeline, os.path.join(MODELS_DIR, "price_model.pkl"))
    print(f"Model saved to {os.path.join(MODELS_DIR, 'price_model.pkl')}")

    # VIF on numeric features (pre-encoding)
    vif_df = compute_vif(X_train[NUMERIC_COLS].dropna())
    if not vif_df.empty:
        print("\nVIF for numeric features:")
        print(vif_df.to_string(index=False))

    # Diagnostic plots
    plot_residuals(y_test.values, y_pred, PLOTS_DIR)

    # Save metrics
    metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4),
               "CV_R2_mean": round(cv_scores.mean(), 4), "CV_R2_std": round(cv_scores.std(), 4)}
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return pipeline, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Mumbai housing price model.")
    parser.add_argument("--data", required=True, help="Path to CSV file")
    parser.add_argument("--ridge", action="store_true", help="Use Ridge regression instead of OLS")
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge alpha (default: 1.0)")
    args = parser.parse_args()

    train(args.data, use_ridge=args.ridge, ridge_alpha=args.alpha)
