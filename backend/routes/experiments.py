"""Experiment and training-configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.schemas import (ExperimentRequest, LoRAConfig,
                             TrainingConfigRequest)
from src.services import evaluation as evaluation_service
from src.services import experiments as experiment_service
from src.utils.config import MODEL_REGISTRY

router = APIRouter(tags=["experiments"])


@router.get("/models")
def list_models():
    return {"models": MODEL_REGISTRY}


@router.post("/experiments", status_code=201)
def create_experiment(request: ExperimentRequest):
    try:
        return experiment_service.create_experiment(
            dataset_version_id=request.dataset_version_id,
            model_id=request.model_id,
            lora_config=request.lora.model_dump() if request.lora else None,
        )
    except experiment_service.ExperimentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/experiments")
def list_experiments():
    return {"experiments": experiment_service.list_experiments()}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return experiment


@router.put("/experiments/{experiment_id}/lora-config")
def update_lora(experiment_id: str, config: LoRAConfig):
    try:
        return experiment_service.update_lora_config(experiment_id, config.model_dump())
    except experiment_service.ExperimentError as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@router.post("/training/config")
def save_training_config(request: TrainingConfigRequest):
    experiment = experiment_service.get_experiment(request.experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        written = experiment_service.write_config_files(experiment)
    except experiment_service.ExperimentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "config": written["config"],
        "yaml_path": str(written["yaml"]),
        "json_path": str(written["json"]),
    }


@router.get("/experiments/{experiment_id}/training-config")
def download_config(experiment_id: str):
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    written = experiment_service.write_config_files(experiment)
    return FileResponse(written["yaml"], media_type="text/yaml", filename="training_config.yaml")


@router.get("/experiments/{experiment_id}/notebook")
def download_notebook(experiment_id: str):
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    path = experiment_service.download_paths(experiment)["notebook"]
    return FileResponse(
        path, media_type="application/x-ipynb+json", filename=f"{experiment_id}_lora_training.ipynb"
    )


@router.get("/experiments/{experiment_id}/package")
def download_package(experiment_id: str):
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    path = experiment_service.download_paths(experiment)["package"]
    return FileResponse(
        path, media_type="application/zip", filename=f"{experiment_id}_package.zip"
    )


@router.get("/experiments/{experiment_id}/compare")
def compare(experiment_id: str):
    if not experiment_service.get_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        return evaluation_service.compare(experiment_id)
    except evaluation_service.EvaluationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
