"""Dataset endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.schemas import PreprocessRequest
from src.data.loader import DatasetError
from src.services import datasets as dataset_service
from src.utils.config import MAX_UPLOAD_BYTES

router = APIRouter(prefix="/datasets", tags=["datasets"])

ALLOWED_CONTENT_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "application/octet-stream",
    "text/plain",
}


async def _read_upload(upload: UploadFile) -> tuple[str, bytes]:
    """Read and validate an uploaded file."""
    if upload.content_type and upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only CSV files are accepted.")
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return upload.filename or "upload.csv", data


@router.post("/upload", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(""),
    text_column: str = Form(...),
    label_column: str = Form(...),
    label_map: str = Form(""),
):
    """Upload a new dataset and create version 1."""
    file: UploadFile = File(...),
    name: str = Form(""),
    text_column: str = Form(...),
    label_column: str = Form(...),
    label_map: str = Form(""),
):
    filename, data = await _read_upload(file)
    mapping = None
    if label_map.strip():
        try:
            mapping = json.loads(label_map)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="label_map must be a JSON object."
            ) from exc
        if not isinstance(mapping, dict):
            raise HTTPException(
                status_code=400, detail="label_map must be a JSON object."
            )
    try:
        result = dataset_service.save_dataset(
            name=name,
            data=data,
            filename=filename,
            source="upload",
            text_column=text_column,
            label_column=label_column,
            label_map=mapping,
        )
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except dataset_service.DatasetServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@router.post("/sample", status_code=201)
def create_sample():
    """Create or return the existing sample dataset."""
    try:
        return dataset_service.create_sample_dataset()
    except dataset_service.DatasetServiceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("")
def list_datasets():
    """List all datasets with their latest versions."""
    return {"datasets": dataset_service.list_datasets()}


@router.get("/versions")
def list_versions():
    """List all processed dataset versions."""
    return {"versions": dataset_service.list_processed_versions()}


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str):
    dataset = dataset_service.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


@router.get("/versions/{version_id}/preview")
def preview(version_id: str, limit: int = 20):
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 200.")
    try:
        return {"rows": dataset_service.preview_version(version_id, limit)}
    except dataset_service.DatasetServiceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/versions/{version_id}/preprocess", status_code=201)
def preprocess(version_id: str, request: PreprocessRequest):
    try:
        version = dataset_service.preprocess_version(
            version_id,
            text_column=request.text_column,
            label_column=request.label_column,
            label_map=request.label_map,
            drop_duplicates=request.drop_duplicates,
            normalize_whitespace=request.normalize_whitespace,
            train=request.train,
            validation=request.validation,
            test=request.test,
            seed=request.seed,
        )
    except dataset_service.DatasetServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return version
