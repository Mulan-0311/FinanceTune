from __future__ import annotations

import os
from pathlib import Path
from typing import TypeAlias

"""Central configuration for FinanceTune.

Every path can be overridden with an environment variable so that tests and
deployments keep their data separate from the repository.
"""

PathLike: TypeAlias = str | os.PathLike

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("FINANCETUNE_DATA", ROOT / "data"))
ARTIFACT_DIR = Path(os.environ.get("FINANCETUNE_ARTIFACTS", ROOT / "artifacts"))
DB_PATH = Path(os.environ.get("FINANCETUNE_DB", DATA_DIR / "financetune.db"))

SAMPLE_DATASET_PATH = DATA_DIR / "sample_financial_phrasebank.csv"
SAMPLE_DATASET_INFO = {
    "name": "Financial PhraseBank (sentences 75% agree)",
    "source": "takala/financial_phrasebank",
    "configuration": "sentences_75agree",
    "license": "CC BY-NC-SA 3.0",
    "license_url": "https://creativecommons.org/licenses/by-nc-sa/3.0/",
    "rows": 3453,
    "notes": (
        "Real sentences from the Financial PhraseBank v1.0 archive. "
        "The dataset is for non-commercial use. Review the license before "
        "redistribution."
    ),
}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = (".csv",)
ALLOWED_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")
PREVIEW_ROWS = 12

LABELS = ("negative", "neutral", "positive")

# Numbers are only mapped when the user confirms the mapping. The default
# follows the Financial PhraseBank encoding used by the Hugging Face loader.
DEFAULT_LABEL_MAP = {"0": "negative", "1": "neutral", "2": "positive"}

LABEL_ALIASES = {
    "neg": "negative",
    "negative": "negative",
    "neu": "neutral",
    "neutral": "neutral",
    "pos": "positive",
    "positive": "positive",
}

DEFAULT_SPLIT = {"train": 0.8, "validation": 0.1, "test": 0.1, "seed": 42}

LORA_DEFAULTS = {
    "mode": "lora",  # "lora" or "qlora"
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "learning_rate": 0.0002,
    "epochs": 2,
    "batch_size": 1,
    "gradient_accumulation": 8,
    "max_sequence_length": 256,
    "seed": 42,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}

LORA_BOUNDS = {
    "rank": (1, 256),
    "alpha": (1, 512),
    "dropout": (0.0, 0.9),
    "learning_rate": (1e-6, 1e-2),
    "epochs": (1, 20),
    "batch_size": (1, 64),
    "gradient_accumulation": (1, 64),
    "max_sequence_length": (64, 2048),
    "seed": (0, 2**31 - 1),
}

PROMPT_TEMPLATE = (
    "You are a financial sentiment classifier.\n"
    "Reply with exactly one word: positive, negative, or neutral.\n\n"
    "Sentence: {text}\n"
    "Sentiment:"
)

DECODING_DEFAULTS = {
    "max_new_tokens": 4,
    "do_sample": False,
    "temperature": None,
    "num_beams": 1,
}

MODEL_REGISTRY = [
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "name": "Qwen2.5 0.5B Instruct",
        "parameters": "0.5B",
        "license": "Apache-2.0",
        "architectures": ["Qwen2ForCausalLM"],
        "hardware": "QLoRA: 6 GB VRAM. LoRA fp16: 6 GB VRAM. CPU works but is slow.",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "card_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "main",
    },
    {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "name": "Qwen2.5 1.5B Instruct",
        "parameters": "1.5B",
        "license": "Apache-2.0",
        "architectures": ["Qwen2ForCausalLM"],
        "hardware": "QLoRA: 8 GB VRAM. LoRA fp16: 12 GB VRAM.",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "card_url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "main",
    },
    {
        "id": "Qwen/Qwen2.5-3B-Instruct",
        "name": "Qwen2.5 3B Instruct",
        "parameters": "3B",
        "license": "Qwen Research License",
        "architectures": ["Qwen2ForCausalLM"],
        "hardware": "QLoRA: 12 GB VRAM. LoRA fp16: 20 GB VRAM.",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "card_url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        "revision": "main",
    },
]

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

STALE_IMPORT_HOURS = 24


def model_entry(model_id: str) -> dict | None:
    for model in MODEL_REGISTRY:
        if model["id"] == model_id:
            return model
    return None


def ensure_dirs() -> None:
    """Ensure all required directories exist."""
    for path in (
        DATA_DIR,
        ARTIFACT_DIR,
        ARTIFACT_DIR / "datasets",
        ARTIFACT_DIR / "adapters",
        ARTIFACT_DIR / "evaluations",
        ARTIFACT_DIR / "logs",
        ARTIFACT_DIR / "notebooks",
        ARTIFACT_DIR / "packages",
    ):
        path.mkdir(parents=True, exist_ok=True)
