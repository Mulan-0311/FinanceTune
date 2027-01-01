import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.services import datasets as dataset_service
from src.services import experiments as experiment_service
from src.utils.config import DEFAULT_MODEL_ID

client = TestClient(app)


@pytest.fixture(scope="module")
def prepared_version():
    sample = dataset_service.create_sample_dataset()
    version = dataset_service.preprocess_version(
        sample["version"]["id"], text_column="sentence", label_column="label", seed=42
    )
    return version


@pytest.fixture(scope="module")
def experiment(prepared_version):
    return experiment_service.create_experiment(
        dataset_version_id=prepared_version["id"], model_id=DEFAULT_MODEL_ID
    )


def adapter_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "adapter_config.json",
            json.dumps(
                {"base_model_name_or_path": DEFAULT_MODEL_ID, "r": 16, "lora_alpha": 32}
            ),
        )
        archive.writestr("adapter_model.safetensors", b"not-a-real-tensor")
    return buffer.getvalue()


def predictions_for(version, mode="correct"):
    frame = dataset_service.test_split(version)
    lines = []
    for _, row in frame.iterrows():
        gold = str(row["label"])
        pred = (
            gold
            if mode == "correct"
            else ("negative" if gold != "negative" else "positive")
        )
        lines.append(
            json.dumps(
                {
                    "id": str(row["id"]),
                    "text": str(row["text"]),
                    "gold": gold,
                    "pred": pred,
                }
            )
        )
    return "\n".join(lines).encode("utf-8")


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "model_runtime" in response.json()


def test_models_endpoint():
    response = client.get("/models")
    assert response.status_code == 200
    assert any(model["id"] == DEFAULT_MODEL_ID for model in response.json()["models"])


def test_upload_rejects_non_csv():
    response = client.post(
        "/datasets/upload",
        files={"file": ("bad.txt", b"text,label\nhello,positive\n", "text/plain")},
        data={"text_column": "text", "label_column": "label"},
    )
    assert response.status_code == 400


def test_upload_requires_mapping():
    response = client.post(
        "/datasets/upload", files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")}
    )
    assert response.status_code == 422


def test_upload_and_validation_report():
    payload = b"sentence,label\nOperating profit rose,positive\nLosses increased,negative\nRevenue was flat,neutral\n"
    response = client.post(
        "/datasets/upload",
        files={"file": ("small.csv", payload, "text/csv")},
        data={"name": "Small", "text_column": "sentence", "label_column": "label"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["version"]["row_count"] == 3
    assert body["version"]["schema"]["valid"] is False  # too few rows for splits


def test_preprocess_endpoint(prepared_version):
    assert prepared_version["split"]["counts"]["train"] > 0
    response = client.get(f"/datasets/versions/{prepared_version['id']}/preview")
    assert response.status_code == 200
    assert len(response.json()["rows"]) > 0


def test_preprocess_rejects_bad_proportions(prepared_version):
    response = client.post(
        f"/datasets/versions/{prepared_version['id']}/preprocess",
        json={
            "text_column": "sentence",
            "label_column": "label",
            "train": 0.7,
            "validation": 0.2,
            "test": 0.2,
        },
    )
    assert response.status_code == 422


def test_create_experiment_and_config(experiment):
    response = client.get(f"/experiments/{experiment['id']}")
    assert response.status_code == 200
    assert response.json()["model_id"] == DEFAULT_MODEL_ID

    config = client.post("/training/config", json={"experiment_id": experiment["id"]})
    assert config.status_code == 200
    assert config.json()["config"]["lora"]["rank"] == 16

    notebook = client.get(f"/experiments/{experiment['id']}/notebook")
    assert notebook.status_code == 200
    parsed = json.loads(notebook.content)
    assert parsed["nbformat"] == 4

    package = client.get(f"/experiments/{experiment['id']}/package")
    assert package.status_code == 200
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        assert "training_config.yaml" in archive.namelist()
        assert "splits/test.csv" in archive.namelist()


def test_invalid_lora_config_is_rejected(prepared_version):
    response = client.post(
        "/experiments",
        json={"dataset_version_id": prepared_version["id"], "lora": {"rank": 4096}},
    )
    assert response.status_code == 422


def test_import_training_results(experiment):
    log = b"step,epoch,train_loss,validation_loss,learning_rate\n1,0.5,1.2,,\n2,1.0,0.8,0.9,0.0002\n"
    response = client.post(
        "/training/import-results",
        data={"experiment_id": experiment["id"], "status": "completed"},
        files={
            "log_file": ("training_log.csv", log, "text/csv"),
            "adapter_file": ("adapter.zip", adapter_zip(), "application/zip"),
        },
    )
    assert response.status_code == 201
    job = response.json()
    assert job["display_status"] == "Imported"
    assert len(job["metrics"]) == 2

    status = client.get(f"/training/{job['id']}/status")
    assert status.status_code == 200
    assert status.json()["has_live_integration"] is False


def test_import_rejects_unsafe_adapter(experiment):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../../evil.txt", "x")
        archive.writestr("adapter_config.json", "{}")
    response = client.post(
        "/training/import-results",
        data={"experiment_id": experiment["id"]},
        files={"adapter_file": ("adapter.zip", buffer.getvalue(), "application/zip")},
    )
    assert response.status_code == 400


def test_evaluation_import_and_comparison(experiment, prepared_version):
    base = client.post(
        "/evaluation/import",
        data={"experiment_id": experiment["id"], "model_kind": "base"},
        files={
            "file": (
                "base.jsonl",
                predictions_for(prepared_version),
                "application/octet-stream",
            )
        },
    )
    assert base.status_code == 201, base.text
    tuned = client.post(
        "/evaluation/import",
        data={"experiment_id": experiment["id"], "model_kind": "lora"},
        files={
            "file": (
                "lora.jsonl",
                predictions_for(prepared_version),
                "application/octet-stream",
            )
        },
    )
    assert tuned.status_code == 201, tuned.text
    assert tuned.json()["metrics"]["accuracy"] == 1.0

    comparison = client.get(f"/experiments/{experiment['id']}/comparison")
    assert comparison.status_code == 200
    body = comparison.json()
    assert body["ready"] is True
    assert body["direction"] == "no_change"
    assert body["provenance"]["prompt_identical"] is True


def test_evaluation_rejects_wrong_gold(experiment, prepared_version):
    frame = dataset_service.test_split(prepared_version)
    row = frame.iloc[0]
    payload = json.dumps(
        {
            "id": str(row["id"]),
            "gold": "negative" if row["label"] != "negative" else "positive",
            "pred": "neutral",
        }
    ).encode("utf-8")
    response = client.post(
        "/evaluation/import",
        data={"experiment_id": experiment["id"], "model_kind": "base"},
        files={"file": ("bad.jsonl", payload, "application/octet-stream")},
    )
    assert response.status_code == 400


def test_predict_validates_input(experiment):
    response = client.post(
        "/predict", json={"experiment_id": experiment["id"], "text": ""}
    )
    assert response.status_code == 422

    long_text = "word " * 600
    response = client.post(
        "/predict", json={"experiment_id": experiment["id"], "text": long_text}
    )
    assert response.status_code == 422


def test_predict_reports_missing_runtime(experiment):
    from src.models.inference import runtime_status

    response = client.post(
        "/predict",
        json={"experiment_id": experiment["id"], "text": "Operating profit rose 4%."},
    )
    if runtime_status()["available"]:
        assert response.status_code in (200, 503)
    else:
        assert response.status_code == 503
        assert "not installed" in response.json()["detail"]


def test_unknown_experiment_returns_404():
    response = client.post(
        "/predict", json={"experiment_id": "exp_missing", "text": "hello"}
    )
    assert response.status_code == 404
