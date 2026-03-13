"""
api_server.py
-------------
Flask API server for Mumbai housing price prediction.

Endpoints:
  GET  /health         - Health check
  POST /predict        - Predict price from JSON input
  GET  /metadata       - Return known categorical values for frontend dropdowns
  GET  /metrics        - Return last training metrics

Run:
    python src/api_server.py
Or via gunicorn:
    gunicorn --chdir src api_server:app
"""

import os
import sys
import json

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Allow imports from src/ when running directly
sys.path.insert(0, os.path.dirname(__file__))
from predict import load_model, load_metadata, predict_single

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
WEB_DIR = os.path.join(os.path.dirname(__file__), "..", "web")

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="")
CORS(app)

# Load model once at startup (fail loudly if not found)
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = load_model()
    return _pipeline


# ────────────────────────────────────────────────
# Static frontend routes
# ────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


# ────────────────────────────────────────────────
# API routes
# ────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Simple health check. Also verifies model is loaded."""
    try:
        get_pipeline()
        model_ready = True
    except FileNotFoundError:
        model_ready = False
    return jsonify({"status": "ok", "model_ready": model_ready}), 200


@app.route("/metadata", methods=["GET"])
def metadata():
    """
    Return known categorical values for each categorical column.
    Useful for populating dropdowns in the frontend.
    """
    meta = load_metadata()
    return jsonify(meta), 200


@app.route("/metrics", methods=["GET"])
def metrics():
    """Return last training evaluation metrics."""
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        return jsonify({"error": "No metrics found. Train the model first."}), 404
    with open(metrics_path) as f:
        data = json.load(f)
    return jsonify(data), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict housing price.

    Expected JSON body:
    {
        "bhk":      <number>,
        "type":     <string>,
        "area":     <number>,
        "age":      <string: "New" | "Resale" | "Unknown">,
        "region":   <string>,
        "status":   <string>
    }

    Returns:
    {
        "predicted_price_lakhs": <float>,
        "unit": "Lakhs"
    }
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # Validate required fields
    required_fields = {"bhk", "type", "area", "age", "region", "status"}
    missing = required_fields - set(data.keys())
    if missing:
        return jsonify({"error": f"Missing required fields: {sorted(missing)}"}), 400

    # Validate numeric fields
    numeric_fields = {"bhk", "area"}
    for field in numeric_fields:
        try:
            data[field] = float(data[field])
        except (TypeError, ValueError):
            return jsonify({"error": f"Field '{field}' must be a number."}), 400

    # Validate string fields
    string_fields = {"type", "region", "status", "age"}
    for field in string_fields:
        if not isinstance(data[field], str) or not data[field].strip():
            return jsonify({"error": f"Field '{field}' must be a non-empty string."}), 400

    # Run prediction
    try:
        pipeline = get_pipeline()
        result = predict_single(
            pipeline,
            bhk=data["bhk"],
            type_=data["type"],
            area=data["area"],
            age=data["age"],
            region=data["region"],
            status=data["status"],
        )
        return jsonify(result), 200
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"Starting Flask server on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
