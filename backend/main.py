"""FinanceTune FastAPI backend."""

from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.routes import datasets, evaluations, experiments, training
from src.db import init_db, now_iso, query_one
from src.models.inference import runtime_status
from src.utils.config import DB_PATH, ensure_dirs

app = FastAPI(
    title="FinanceTune API",
    version="0.1.0",
    description="Dataset preparation, LoRA training export, evaluation and inference for financial sentiment.",
)

_origins = [
    origin.strip()
    for origin in os.environ.get(
        "FINANCETUNE_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/predict"):
        response.headers["Cache-Control"] = "no-store"
    return response


init_db()
ensure_dirs()


@app.get("/health")
def health():
    row = query_one("SELECT COUNT(*) AS datasets FROM datasets")
    return {
        "status": "ok",
        "time": now_iso(),
        "database": str(DB_PATH),
        "datasets": int(row["datasets"]) if row else 0,
        "model_runtime": runtime_status(),
    }


app.include_router(datasets.router)
app.include_router(experiments.router)
app.include_router(training.router)
app.include_router(evaluations.router)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    # Do not echo internal errors or user data back to the client.
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
