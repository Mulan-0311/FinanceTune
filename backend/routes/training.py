from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.services import experiments as experiment_service
from src.services import training as training_service
from src.utils.config import MAX_UPLOAD_BYTES

"""Training status and result import endpoints."""

router = APIRouter(prefix="/training", tags=["training"])


async def _optional_upload(upload: UploadFile | None) -> tuple[str, bytes] | None:
    if upload is None or not upload.filename:
        return None
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="The file is larger than the 10 MB limit."
        )
    return upload.filename, data


@router.post("/import-results", status_code=201)
async def import_results(
    experiment_id: str = Form(...),
    status: str = Form("completed"),
    environment: str = Form("Google Colab"),
    notes: str = Form(""),
    log_file: UploadFile | None = File(None),
    adapter_file: UploadFile | None = File(None),
    metrics_file: UploadFile | None = File(None),
):
    if not experiment_service.get_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        job = training_service.import_results(
            experiment_id,
            log_file=await _optional_upload(log_file),
            adapter_file=await _optional_upload(adapter_file),
            metrics_file=await _optional_upload(metrics_file),
            environment=environment,
            status=status,
            notes=notes,
        )
    except training_service.TrainingImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job


@router.get("/{job_id}/status")
def get_status(job_id: str):
    job = training_service.get_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return job


@router.get("/experiment/{experiment_id}/latest")
def latest(experiment_id: str):
    if not experiment_service.get_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")
    job = training_service.latest_job(experiment_id)
    return {"job": job, "has_results": job is not None}
