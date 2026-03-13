/**
 * app.js — Mumbai Housing Price Predictor
 *
 * Responsibilities:
 *  1. Fetch /metadata on load → populate dropdowns
 *  2. Fetch /metrics on load → show model performance
 *  3. Handle form submit → POST /predict → render result
 *  4. Client-side validation with clear error feedback
 */

const API_BASE = "";          // same origin (Flask serves both)
const PREDICT_URL  = `${API_BASE}/predict`;
const METADATA_URL = `${API_BASE}/metadata`;
const METRICS_URL  = `${API_BASE}/metrics`;

// ── DOM references ────────────────────────────────────────────────────────────
const form         = document.getElementById("predict-form");
const submitBtn    = document.getElementById("submit-btn");
const resetBtn     = document.getElementById("reset-btn");
const resultPanel  = document.getElementById("result-panel");
const resultContent= document.getElementById("result-content");
const errorPanel   = document.getElementById("error-panel");
const errorMsg     = document.getElementById("error-message");
const metricsSection = document.getElementById("metrics-section");
const metricsGrid  = document.getElementById("metrics-grid");

// ── Initialise ────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  loadMetadata();
  loadMetrics();
  form.addEventListener("submit", handleSubmit);
  resetBtn.addEventListener("click", handleReset);
});

// ── Populate dropdowns from /metadata ────────────────────────────────────────
async function loadMetadata() {
  try {
    const resp = await fetch(METADATA_URL);
    if (!resp.ok) return;                        // silently skip if not ready
    const data = await resp.json();
    const catValues = data.categorical_unique_values || {};

    // locality is a free-text field — not in metadata, skip it
    const dropdownMap = {
      type:   "type",
      region: "region",
      status: "status",
    };

    for (const [field, selectId] of Object.entries(dropdownMap)) {
      const values = catValues[field] || [];
      const select = document.getElementById(selectId);
      if (!select) continue;
      values.forEach(val => {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = val;
        select.appendChild(opt);
      });
    }
  } catch (_) {
    // metadata unavailable — user can still type values manually
  }
}

// ── Load model metrics from /metrics ─────────────────────────────────────────
async function loadMetrics() {
  try {
    const resp = await fetch(METRICS_URL);
    if (!resp.ok) return;
    const data = await resp.json();

    const metricDefs = [
      { key: "MAE",       label: "MAE (Lakhs)",  decimals: 2 },
      { key: "RMSE",      label: "RMSE (Lakhs)", decimals: 2 },
      { key: "R2",        label: "R²",            decimals: 4 },
      { key: "CV_R2_mean",label: "CV R² (mean)",  decimals: 4 },
    ];

    metricsGrid.innerHTML = "";
    metricDefs.forEach(({ key, label, decimals }) => {
      if (data[key] === undefined) return;
      const card = document.createElement("div");
      card.className = "metric-card";
      card.innerHTML = `
        <div class="m-label">${label}</div>
        <div class="m-value">${Number(data[key]).toFixed(decimals)}</div>
      `;
      metricsGrid.appendChild(card);
    });

    metricsSection.classList.remove("hidden");
  } catch (_) {
    // metrics unavailable
  }
}

// ── Form submission ───────────────────────────────────────────────────────────
async function handleSubmit(e) {
  e.preventDefault();
  clearMessages();

  if (!validateForm()) return;

  setLoading(true);

  const payload = {
    bhk:    parseFloat(document.getElementById("bhk").value),
    type:   document.getElementById("type").value.trim(),
    area:   parseFloat(document.getElementById("area").value),
    age:    document.getElementById("age").value.trim(),
    region: document.getElementById("region").value.trim(),
    status: document.getElementById("status").value.trim(),
  };
  // locality is display-only — captured separately for the result card
  const localityDisplay = document.getElementById("locality").value.trim();

  try {
    const resp = await fetch(PREDICT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await resp.json();

    if (!resp.ok) {
      showError(data.error || `Server error (${resp.status})`);
    } else {
      showResult(data, payload, localityDisplay);
    }
  } catch (err) {
    showError("Could not reach the server. Make sure the API is running.");
  } finally {
    setLoading(false);
  }
}

// ── Client-side validation ────────────────────────────────────────────────────
function validateForm() {
  let valid = true;

  const numericFields = [
    { id: "bhk",  label: "BHK",  min: 1,   max: 20 },
    { id: "area", label: "Area", min: 50,  max: 100000 },
  ];

  numericFields.forEach(({ id, label, min, max }) => {
    const el = document.getElementById(id);
    const val = parseFloat(el.value);
    el.classList.remove("invalid");
    if (isNaN(val) || val < min || val > max) {
      el.classList.add("invalid");
      showError(`${label} must be a number between ${min} and ${max}.`);
      valid = false;
    }
  });

  const selectFields = ["type", "region", "status", "age"];  // locality is free-text, not validated as select
  selectFields.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove("invalid");
    if (!el.value || !el.value.trim()) {
      el.classList.add("invalid");
      if (valid) showError(`Please select a value for ${id}.`);
      valid = false;
    }
  });

  return valid;
}

// ── Display helpers ───────────────────────────────────────────────────────────
function showResult(data, payload, localityDisplay) {
  const price = data.predicted_price_lakhs;
  const crores = (price / 100).toFixed(2);
  const locationStr = localityDisplay
    ? `${localityDisplay}, ${payload.region}`
    : payload.region;

  resultContent.innerHTML = `
    <p class="price-label">Estimated Price</p>
    <p class="price-value">&#8377; ${price.toFixed(2)}</p>
    <p class="price-unit">Lakhs &nbsp;|&nbsp; &#8377; ${crores} Crores</p>
    <p style="margin-top:.75rem;font-size:.82rem;color:var(--color-muted);">
      ${payload.bhk} BHK &middot; ${payload.area} sq ft &middot; ${locationStr}
    </p>
  `;
  resultPanel.classList.remove("hidden");
  resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorPanel.classList.remove("hidden");
}

function clearMessages() {
  resultPanel.classList.add("hidden");
  errorPanel.classList.add("hidden");
  resultContent.innerHTML = "";
  errorMsg.textContent = "";
  document.querySelectorAll(".invalid").forEach(el => el.classList.remove("invalid"));
}

function handleReset() {
  clearMessages();
  // Reset selects back to placeholder; clear locality text input
  ["type", "region", "status", "age"].forEach(id => {
    document.getElementById(id).selectedIndex = 0;
  });
  document.getElementById("locality").value = "";
}

function setLoading(loading) {
  submitBtn.disabled = loading;
  submitBtn.innerHTML = loading
    ? `<span class="spinner"></span> Predicting…`
    : "Predict Price";
}
