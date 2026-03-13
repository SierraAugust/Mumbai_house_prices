"""
test_api.py
-----------
Integration tests for the Flask API (api_server.py).
Uses Flask test client — no server needs to be running.
"""

import sys
import os
import json
import pytest
import numpy as np
import pandas as pd
import joblib

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def trained_model(tmp_path_factory):
    """
    Train a minimal model on synthetic data and save it to a temp models/ dir.
    Returns the temp models path.

    Notes:
    - age is categorical ("New"/"Resale"/"Unknown"), not numeric
    - locality is NOT a model feature (excluded from CATEGORICAL_COLS)
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from data_prep import build_preprocessor, NUMERIC_COLS, CATEGORICAL_COLS

    models_dir = tmp_path_factory.mktemp("models")

    # Synthetic training data matching current schema
    n = 50
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "bhk":    rng.integers(1, 5, n).astype(float),
        "area":   rng.integers(400, 3000, n).astype(float),
        "type":   np.random.choice(["Apartment", "Villa"], n),
        "region": np.random.choice(["Western", "Central"], n),
        "status": np.random.choice(["Ready to move", "Under Construction"], n),
        "age":    np.random.choice(["New", "Resale", "Unknown"], n),
    })
    y = rng.uniform(30, 300, n)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    preprocessor = build_preprocessor()
    pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
    pipeline.fit(X, y)

    joblib.dump(pipeline, models_dir / "price_model.pkl")

    metadata = {
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categorical_unique_values": {
            "type":   ["Apartment", "Villa"],
            "region": ["Western", "Central"],
            "status": ["Ready to move", "Under Construction"],
            "age":    ["New", "Resale", "Unknown"],
        }
    }
    with open(models_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    metrics = {"MAE": 10.0, "RMSE": 15.0, "R2": 0.75, "CV_R2_mean": 0.70, "CV_R2_std": 0.05}
    with open(models_dir / "metrics.json", "w") as f:
        json.dump(metrics, f)

    return str(models_dir)


@pytest.fixture(scope="session")
def client(trained_model, monkeypatch_session):
    """Create a Flask test client with the trained model dir patched in."""
    import api_server

    # Patch model path to use temp dir
    monkeypatch_session.setattr(
        "predict.MODEL_PATH",
        os.path.join(trained_model, "price_model.pkl")
    )
    monkeypatch_session.setattr(
        "predict.METADATA_PATH",
        os.path.join(trained_model, "metadata.json")
    )
    monkeypatch_session.setattr(
        "api_server.MODELS_DIR", trained_model
    )
    # Reset cached pipeline so it picks up new path
    api_server._pipeline = None

    app = api_server.app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture(scope="session")
def monkeypatch_session():
    """Session-scoped monkeypatch."""
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


# ── Payload helpers ───────────────────────────────────────────────────────────

# locality is excluded (not a model feature); age is now a string category
VALID_PAYLOAD = {
    "bhk":    3,
    "type":   "Apartment",
    "area":   1200,
    "age":    "New",
    "region": "Western",
    "status": "Ready to move",
}


def post_predict(client, payload):
    return client.post(
        "/predict",
        data=json.dumps(payload),
        content_type="application/json",
    )


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_returns_ok(self, client):
        data = resp_json(client.get("/health"))
        assert data["status"] == "ok"


# ── /metadata ────────────────────────────────────────────────────────────────

class TestMetadata:
    def test_metadata_returns_200(self, client):
        resp = client.get("/metadata")
        assert resp.status_code == 200

    def test_metadata_has_categorical_values(self, client):
        data = resp_json(client.get("/metadata"))
        assert "categorical_unique_values" in data

    def test_metadata_has_type_and_status(self, client):
        data = resp_json(client.get("/metadata"))
        cat = data["categorical_unique_values"]
        assert "type" in cat
        assert "status" in cat


# ── /metrics ─────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_metrics_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200

    def test_metrics_has_r2(self, client):
        data = resp_json(client.get("/metrics"))
        assert "R2" in data


# ── /predict (valid inputs) ───────────────────────────────────────────────────

class TestPredictValid:
    def test_returns_200(self, client):
        resp = post_predict(client, VALID_PAYLOAD)
        assert resp.status_code == 200

    def test_returns_price_in_lakhs(self, client):
        data = resp_json(post_predict(client, VALID_PAYLOAD))
        assert "predicted_price_lakhs" in data
        assert isinstance(data["predicted_price_lakhs"], float)

    def test_returns_unit_field(self, client):
        data = resp_json(post_predict(client, VALID_PAYLOAD))
        assert data.get("unit") == "Lakhs"

    def test_price_is_non_negative(self, client):
        data = resp_json(post_predict(client, VALID_PAYLOAD))
        assert data["predicted_price_lakhs"] >= 0

    def test_numeric_fields_as_strings_coerced(self, client):
        """bhk and area can be sent as numeric strings — API coerces them."""
        payload = {**VALID_PAYLOAD, "bhk": "3", "area": "1200"}
        resp = post_predict(client, payload)
        assert resp.status_code == 200

    def test_locality_field_ignored_in_payload(self, client):
        """Extra locality field should be silently ignored (not a required field)."""
        payload = {**VALID_PAYLOAD, "locality": "Bandra"}
        resp = post_predict(client, payload)
        assert resp.status_code == 200


# ── /predict (invalid inputs) ────────────────────────────────────────────────

class TestPredictInvalid:
    def test_empty_body_returns_400(self, client):
        resp = client.post("/predict", data="", content_type="application/json")
        assert resp.status_code == 400

    def test_missing_bhk_returns_400(self, client):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "bhk"}
        resp = post_predict(client, payload)
        assert resp.status_code == 400

    def test_missing_status_returns_400(self, client):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "status"}
        data = resp_json(post_predict(client, payload))
        assert "error" in data

    def test_non_numeric_bhk_returns_400(self, client):
        payload = {**VALID_PAYLOAD, "bhk": "not_a_number"}
        resp = post_predict(client, payload)
        assert resp.status_code == 400

    def test_non_numeric_area_returns_400(self, client):
        payload = {**VALID_PAYLOAD, "area": "big"}
        resp = post_predict(client, payload)
        assert resp.status_code == 400

    def test_empty_age_returns_400(self, client):
        """age is now a required string field — empty string should 400."""
        payload = {**VALID_PAYLOAD, "age": "   "}
        resp = post_predict(client, payload)
        assert resp.status_code == 400

    def test_error_response_has_error_key(self, client):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "status"}
        data = resp_json(post_predict(client, payload))
        assert "error" in data


# ── Helpers ───────────────────────────────────────────────────────────────────

def resp_json(resp):
    return json.loads(resp.data)
