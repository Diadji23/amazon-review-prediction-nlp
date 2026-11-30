FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-deps .

COPY models/sentiment_pipeline.joblib models/
COPY reports/metrics.json reports/

RUN useradd --create-home --uid 1000 app
USER app

ENV MODEL_PATH=/app/models/sentiment_pipeline.joblib \
    METRICS_PATH=/app/reports/metrics.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "review_sentiment.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
