"""Sentiment inference with an optional Hugging Face runtime.

PyTorch, Transformers, PEFT and BitsAndBytes are optional. The dashboard and
the API stay usable without them; inference reports clearly when the runtime
is not installed.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

from src.utils.config import DECODING_DEFAULTS, LABELS, PROMPT_TEMPLATE, model_entry

MAX_INPUT_CHARS = 2000


class InferenceError(ValueError):
    pass


class RuntimeUnavailable(RuntimeError):
    def __init__(self, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.missing = missing or []


def _has(module: str) -> bool:
    """Check if a Python module is available."""
    return importlib.util.find_spec(module) is not None


def runtime_status() -> dict:
    """Return the status of the ML runtime dependencies."""
    required = {"torch": "torch", "transformers": "transformers", "peft": "peft"}
    missing = [package for module, package in required.items() if not _has(module)]
    if missing:
        return {
            "available": False,
            "missing": missing,
            "reason": (
                "The local model runtime is not installed ("
                + ", ".join(missing)
                + "). Install requirements-ml.txt to run inference here. "
                "You can still export the adapter and evaluate in Colab."
            ),
        }
    return {"available": True, "missing": [], "reason": "Model runtime is installed."}


def build_prompt(text: str) -> str:
    """Build a prompt for sentiment classification."""
    return PROMPT_TEMPLATE.format(text=text.strip())


def parse_label(text: str) -> str | None:
    """Parse a sentiment label from generated text."""
    lowered = text.lower()
    for label in LABELS:
        if label in lowered:
            first = min(lowered.find(item) for item in LABELS if item in lowered)
            return next(
                item
                for item in LABELS
                if item in lowered and lowered.find(item) == first
            )
    return None


class SentimentPredictor:
    """Lazy wrapper around a causal language model and an optional adapter."""

    def __init__(
        self, base_model: str, adapter_dir: str | None = None, mode: str = "lora"
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs = {"dtype": dtype}
        if mode == "qlora" and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        if "device_map" not in kwargs:
            model.to(self.device)
        if adapter_dir:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        self.model = model
        self.base_model = base_model
        self.adapter_dir = adapter_dir

        first_tokens = {}
        for label in LABELS:
            ids = self.tokenizer.encode(f" {label}", add_special_tokens=False)
            if ids:
                first_tokens[label] = ids[0]
        self.label_token_ids = first_tokens

    def predict(self, text: str) -> dict:
        """Run sentiment prediction on input text."""
        torch = self.torch
        prompt = build_prompt(text)
        messages = [{"role": "user", "content": prompt}]
        if getattr(self.tokenizer, "chat_template", None):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = prompt
        inputs = self.tokenizer(
            rendered, return_tensors="pt", truncation=True, max_length=2048
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=DECODING_DEFAULTS["max_new_tokens"],
                do_sample=False,
                num_beams=1,
                output_scores=True,
                return_dict_in_generate=True,
            )
        generated = self.tokenizer.decode(
            output.sequences[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        label = parse_label(generated)

        scores = None
        if output.scores and self.label_token_ids:
            logits = output.scores[0][0]
            ids = list(self.label_token_ids.values())
            values = torch.softmax(logits[ids].float(), dim=-1).tolist()
            scores = {
                name: round(float(value), 4)
                for name, value in zip(self.label_token_ids.keys(), values)
            }
        return {
            "label": label or "neutral",
            "parsed": label is not None,
            "raw_output": generated[:80],
            "scores": scores,
        }


_cache: dict[tuple, SentimentPredictor] = {}
_lock = threading.Lock()


def _get_predictor(experiment: dict) -> SentimentPredictor:
    """Get or create a cached SentimentPredictor for the experiment."""
    status = runtime_status()
    if not status["available"]:
        raise RuntimeUnavailable(status["reason"], status["missing"])
    adapter = experiment.get("adapter")
    adapter_dir = adapter["artifact_path"] if adapter else None
    mode = (experiment.get("lora") or {}).get("mode", "lora")
    key = (experiment["model_id"], adapter_dir, mode)
    with _lock:
        if key not in _cache:
            try:
                _cache[key] = SentimentPredictor(
                    experiment["model_id"], adapter_dir, mode
                )
            except Exception as exc:  # pragma: no cover - depends on model download
                raise RuntimeUnavailable(
                    f"The model could not be loaded: {exc}"
                ) from exc
        return _cache[key]


def predict(experiment: dict, text: str) -> dict:
    """Run sentiment prediction for an experiment on input text."""
    clean = (text or "").strip()
    if not clean:
        raise InferenceError("Enter some text to classify.")
    if len(clean) > MAX_INPUT_CHARS:
        raise InferenceError(
            f"The text is too long. Use at most {MAX_INPUT_CHARS} characters."
        )
    predictor = _get_predictor(experiment)
    result = predictor.predict(clean)
    adapter = experiment.get("adapter")
    return {
        "label": result["label"],
        "scores": result["scores"],
        "parsed": result["parsed"],
        "raw_output": result["raw_output"],
        "model": {
            "base_model": experiment["model_id"],
            "revision": experiment.get("model_revision") or "main",
            "adapter_version": (
                f"adapter:{adapter['checksum'][:12]}" if adapter else None
            ),
            "experiment_id": experiment["id"],
        },
        "disclaimer": (
            "This is a machine-learning classification result. It is not "
            "financial advice and can be wrong."
        ),
    }


def evaluate_test_split(experiment: dict) -> list[dict]:
    """Run the model over the frozen test split and return prediction rows."""
    from src.services import datasets as dataset_service

    version = experiment["dataset_version"]
    frame = dataset_service.test_split(version)
    predictor = _get_predictor(experiment)
    rows = []
    for _, row in frame.iterrows():
        result = predictor.predict(str(row["text"]))
        rows.append(
            {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "gold": str(row["label"]),
                "pred": result["label"],
                "parse_failed": not result["parsed"],
            }
        )
    return rows
