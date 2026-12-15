# Container for the FinanceTune API with the optional model runtime.
# Build: docker build -f deploy/Dockerfile -t financetune-api .
# Run:   docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" financetune-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FINANCETUNE_DB=/app/data/financetune.db \
    FINANCETUNE_ARTIFACTS=/app/artifacts

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt ./
# CPU-only PyTorch keeps the image small. Replace with a CUDA base image for GPU inference.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir transformers==4.46.3 peft==0.13.2 accelerate==1.1.1

COPY . .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/artifacts \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
