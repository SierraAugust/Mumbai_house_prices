# Mumbai Housing Price Predictor

A college project demonstrating end-to-end linear regression (OLS) on Mumbai housing data,
served via a Flask API with a plain HTML/JS frontend.

## Project structure

```
mumb-proj/
├── data/
│   └── mumbai_housing.csv       ← place your CSV here
├── models/                      ← auto-created by training
│   ├── price_model.pkl
│   ├── metadata.json
│   ├── metrics.json
│   └── plots/
│       ├── residuals_vs_fitted.png
│       └── qq_plot.png
├── notebooks/
│   └── explore_and_train.ipynb  ← exploratory analysis
├── src/
│   ├── data_prep.py             ← cleaning + preprocessing
│   ├── model_train.py           ← training script
│   ├── predict.py               ← inference utility
│   └── api_server.py            ← Flask API
├── web/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── tests/
│   ├── test_data_prep.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Data dictionary

| Column       | Type        | Description                                    |
|--------------|-------------|------------------------------------------------|
| `bhk`        | numeric     | Number of bedrooms                             |
| `type`       | categorical | Property type (Apartment, Villa, etc.)         |
| `locality`   | categorical | Neighbourhood name                             |
| `area`       | numeric     | Built-up area in sq ft                         |
| `price`      | numeric     | Raw price (unit given by `price_unit`)         |
| `price_unit` | categorical | "Lakhs" or "Crores"                            |
| `region`     | categorical | Broad Mumbai region (Western, Central, etc.)   |
| `status`     | categorical | Ready to move / Under construction             |
| `age`        | numeric     | Years since construction                       |

**Derived target:** `price_lakhs` = `price` × (100 if Crores, else 1)

## Quickstart (local)

### 1. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Place your CSV

```
data/mumbai_housing.csv
```

### 3. Train the model

```bash
python src/model_train.py --data data/mumbai_housing.csv
```

Optional Ridge regression:
```bash
python src/model_train.py --data data/mumbai_housing.csv --ridge --alpha 10
```

This saves `models/price_model.pkl`, `models/metadata.json`, `models/metrics.json`,
and diagnostic plots to `models/plots/`.

### 4. Run the API + frontend

```bash
python src/api_server.py
```

Open `http://localhost:5000` in your browser.

### 5. Run tests

```bash
pytest tests/ -v
```

## API reference

### `GET /health`

```json
{ "status": "ok", "model_ready": true }
```

### `GET /metadata`

Returns known categorical values for populating dropdowns.

```json
{
  "categorical_unique_values": {
    "type":     ["Apartment", "Villa", ...],
    "locality": ["Bandra", "Andheri", ...],
    "region":   ["Western", "Central", ...],
    "status":   ["Ready", "Under Construction"]
  }
}
```

### `GET /metrics`

Returns last training evaluation metrics.

```json
{ "MAE": 12.5, "RMSE": 18.3, "R2": 0.82, "CV_R2_mean": 0.79, "CV_R2_std": 0.04 }
```

### `POST /predict`

**Request body:**
```json
{
  "bhk":      3,
  "type":     "Apartment",
  "locality": "Bandra",
  "area":     1200,
  "age":      5,
  "region":   "Western",
  "status":   "Ready"
}
```

**Response:**
```json
{ "predicted_price_lakhs": 145.30, "unit": "Lakhs" }
```

**Error (400):**
```json
{ "error": "Missing required fields: ['bhk']" }
```

## Docker

### Build and run

```bash
# 1. Train (runs once, writes to models/)
docker compose --profile train up train

# 2. Serve
docker compose up web
```

Open `http://localhost:5000`.

## Model notes and limitations

- **Algorithm:** Ordinary Least Squares (OLS) via `sklearn.linear_model.LinearRegression`
- **Preprocessing:** median imputation for numerics, most-frequent imputation + one-hot encoding for categoricals
- **Validation:** 80/20 train/test split + 5-fold cross-validation
- **Diagnostics:** residual plot and QQ-plot saved to `models/plots/`

**Known limitations:**
- Linear regression assumes a linear relationship between features and price; non-linearities
  (e.g., location premium, luxury segment) may not be well captured.
- `locality` can be high-cardinality — unseen localities at inference will produce zero contribution
  from that feature (OHE `handle_unknown="ignore"`).
- Time/seasonality effects are not modelled unless your data includes a date column.
- Outlier prices (ultra-luxury segment) can skew coefficients; consider log-transforming the
  target for a more stable model.

## CLI prediction (no server)

```bash
python src/predict.py \
  --bhk 3 --type Apartment --locality Bandra \
  --area 1200 --age 5 --region Western --status Ready
# → Predicted price: 145.30 Lakhs
```
