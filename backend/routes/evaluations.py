"""Evaluation import, retrieval and inference endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.schemas import PredictRequest, RunEvaluationRequest
from src.models import inference
from src.services import evaluation as evaluation_service
from src.services import experiments as experiment_service
from src.utils.config import MAX_UPLOAD_BYTES

router = APIRouter(tags=["evaluation"])


@router.post("/evaluation/import", status_code=201)
async def import_evaluation(
    experiment_id: str = Form(...),
    model_kind: str = Form(...),
    file: UploadFile = File(...),
    model_version: str = Form(""),
    prompt_template: str = Form(""),
):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="The file is larger than the 10 MB limit."
        )
    try:
        return evaluation_service.import_predictions(
            experiment_id,
            model_kind=model_kind,
            data=data,
            filename=file.filename or "predictions.jsonl",
            model_version=model_version or None,
            prompt_template=prompt_template or None,
        )
    except evaluation_service.EvaluationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/evaluation/run", status_code=201)
def run_evaluation(request: RunEvaluationRequest):
    experiment = experiment_service.get_experiment(request.experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    status = inference.runtime_status()
    if not status["available"]:
        raise HTTPException(status_code=503, detail=status["reason"])
    try:
        rows = inference.evaluate_test_split(experiment)
        payload = "\n".join(__import__("json").dumps(row) for row in rows).encode(
            "utf-8"
        )
        return evaluation_service.import_predictions(
            request.experiment_id,
            model_kind=request.model_kind,
            data=payload,
            filename="local_run.jsonl",
            model_version="local runtime",
        )
    except evaluation_service.EvaluationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except inference.InferenceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/evaluation/{evaluation_id}")
def get_evaluation(evaluation_id: str):
    evaluation = evaluation_service.get_evaluation(evaluation_id)
    if not evaluation:
        raise HTTPException(status_code=404, detail="Evaluation not found.")
    return evaluation


@router.get("/experiments/{experiment_id}/evaluations")
def list_evaluations(experiment_id: str):
    if not experiment_service.get_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return {
        "evaluations": evaluation_service.list_evaluations(experiment_id),
        "latest": evaluation_service.latest_by_kind(experiment_id),
    }


@router.get("/experiments/{experiment_id}/comparison")
def comparison(experiment_id: str):
    try:
        return evaluation_service.compare(experiment_id)
    except evaluation_service.EvaluationError as exc:
        status = 404 if "not found" in str(exc).lower() else 409
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@router.post("/predict")
def predict(request: PredictRequest):
    experiment = experiment_service.get_experiment(request.experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        return inference.predict(experiment, request.text)
    except inference.InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except inference.RuntimeUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
