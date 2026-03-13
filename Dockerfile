# ── Build stage ───────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/   ./src/
COPY web/   ./web/
COPY data/  ./data/
COPY models/ ./models/

# ── Runtime ───────────────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PORT=5000

EXPOSE 5000

# Default: run API server (train first if needed via docker-compose command override)
CMD ["python", "src/api_server.py"]
