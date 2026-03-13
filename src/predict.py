"""
predict.py
----------
Utility to load the trained model pipeline and run single or batch predictions.

Usage (CLI):
    python src/predict.py --bhk 3 --type Apartment
                          --area 1200 --age New --region Western --status Ready

Usage (programmatic):
    from predict import load_model, predict_single
    pipeline = load_model()
    result = predict_single(pipeline, bhk=3, type_="Apartment",
                             area=1200, age="New", region="Western", status="Ready")
    print(result)  # {"predicted_price_lakhs": 85.4, "unit": "Lakhs"}
"""

import os
import json
import argparse
import joblib
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "price_model.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")


def load_model():
    """Load the trained pipeline from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run model_train.py first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


def load_metadata() -> dict:
    """Load column metadata saved during training."""
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH) as f:
        return json.load(f)


def predict_single(
    pipeline,
    bhk: float,
    type_: str,
    area: float,
    age: str,
    region: str,
    status: str,
) -> dict:
    """
    Run a single prediction.
    Returns dict with predicted_price_lakhs and unit.
    """
    input_df = pd.DataFrame([{
        "bhk":    bhk,
        "type":   type_,
        "area":   area,
        "age":    age,
        "region": region,
        "status": status,
    }])

    prediction = float(pipeline.predict(input_df)[0])
    prediction = max(prediction, 0.0)  # floor at 0

    return {
        "predicted_price_lakhs": round(prediction, 2),
        "unit": "Lakhs",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Mumbai housing price.")
    parser.add_argument("--bhk", type=float, required=True)
    parser.add_argument("--type", dest="type_", required=True)
    parser.add_argument("--area", type=float, required=True)
    parser.add_argument("--age", type=str, choices=["New", "Resale", "Unknown"], required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--status", required=True)
    args = parser.parse_args()

    pipeline = load_model()
    result = predict_single(
        pipeline,
        bhk=args.bhk,
        type_=args.type_,
        area=args.area,
        age=args.age,
        region=args.region,
        status=args.status,
    )
    print(f"Predicted price: {result['predicted_price_lakhs']} {result['unit']}")
