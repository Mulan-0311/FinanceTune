"""Request and response schemas with explicit bounds."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from src.utils.config import DEFAULT_MODEL_ID, LORA_DEFAULTS


class PreprocessRequest(BaseModel):
    text_column: str = Field(min_length=1, max_length=120)
    label_column: str = Field(min_length=1, max_length=120)
    label_map: dict[str, str] | None = None
    drop_duplicates: bool = True
    normalize_whitespace: bool = False
    train: float = Field(default=0.8, gt=0, lt=1)
    validation: float = Field(default=0.1, gt=0, lt=1)
    test: float = Field(default=0.1, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @field_validator("test")
    @classmethod
    def proportions_add_up(cls, value: float, info):
        data = info.data
        if "train" in data and "validation" in data:
            if abs(data["train"] + data["validation"] + value - 1.0) > 1e-6:
                raise ValueError("The split proportions must add up to 1.0.")
        return value


class LoRAConfig(BaseModel):
    mode: str = Field(default=LORA_DEFAULTS["mode"], pattern="^(lora|qlora)$")
    rank: int = Field(default=LORA_DEFAULTS["rank"], ge=1, le=256)
    alpha: int = Field(default=LORA_DEFAULTS["alpha"], ge=1, le=512)
    dropout: float = Field(default=LORA_DEFAULTS["dropout"], ge=0.0, le=0.9)
    learning_rate: float = Field(default=LORA_DEFAULTS["learning_rate"], gt=0, le=0.01)
    epochs: int = Field(default=LORA_DEFAULTS["epochs"], ge=1, le=20)
    batch_size: int = Field(default=LORA_DEFAULTS["batch_size"], ge=1, le=64)
    gradient_accumulation: int = Field(
        default=LORA_DEFAULTS["gradient_accumulation"], ge=1, le=64
    )
    max_sequence_length: int = Field(
        default=LORA_DEFAULTS["max_sequence_length"], ge=64, le=2048
    )
    seed: int = Field(default=LORA_DEFAULTS["seed"], ge=0, le=2**31 - 1)
    target_modules: list[str] | None = Field(default=None, max_length=32)

    @field_validator("target_modules")
    @classmethod
    def module_names(cls, value: list[str] | None):
        if value is None:
            return value
        cleaned = []
        for module in value:
            name = module.strip()
            if (
                not name
                or len(name) > 80
                or not name.replace("_", "").replace(".", "").isalnum()
            ):
                raise ValueError(f"'{module}' is not a valid module name.")
            cleaned.append(name)
        return cleaned


class ExperimentRequest(BaseModel):
    dataset_version_id: str = Field(min_length=3, max_length=64)
    model_id: str = Field(default=DEFAULT_MODEL_ID, max_length=200)
    lora: LoRAConfig | None = None


class TrainingConfigRequest(BaseModel):
    experiment_id: str = Field(min_length=3, max_length=64)


class PredictRequest(BaseModel):
    experiment_id: str = Field(min_length=3, max_length=64)
    text: str = Field(min_length=1, max_length=2000)


class RunEvaluationRequest(BaseModel):
    experiment_id: str = Field(min_length=3, max_length=64)
    model_kind: str = Field(pattern="^(base|lora)$")
