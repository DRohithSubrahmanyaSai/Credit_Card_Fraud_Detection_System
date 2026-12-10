# FraudSense AI Production Dockerfile
# Multi-stage build for minimal attack surface

FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /app/wheels -r requirements.txt

FROM python:3.11-slim AS runtime

WORKDIR /app

# Create non-root user
RUN useradd -m frauduser && chown -R frauduser /app
USER frauduser

# Copy wheels and install dependencies
COPY --from=builder /app/wheels /app/wheels
COPY --from=builder /app/requirements.txt .
RUN pip install --no-cache-dir --no-deps /app/wheels/*.whl && rm -rf /app/wheels

# Copy application code
COPY --chown=frauduser . .

# Expose Flask port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# Environment variable defaults
ENV FLASK_ENV=production
ENV PORT=5000

CMD ["python", "app.py"]