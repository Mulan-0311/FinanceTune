"""Shared helpers for the FinanceTune training and evaluation scripts.

Run these scripts in a GPU environment (for example Google Colab) with
requirements-ml.txt installed. They are not imported by the dashboard.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

LABELS = ("negative", "neutral", "positive")
MAX_PROMPT_TOKENS = 2048


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_id: str, mode: str = "lora"):
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    # Transformers v5 renamed torch_dtype to dtype. Older releases accept dtype too.
    kwargs: dict = {"dtype": dtype}
    if mode == "qlora":
        if device != "cuda":
            raise RuntimeError("QLoRA needs a CUDA GPU. Use mode 'lora' on CPU.")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    return model, device


def build_prompt(template: str, text: str) -> str:
    return template.format(text=str(text).strip())


def render_chat(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def tokenize_example(tokenizer, template: str, text: str, label: str) -> dict:
    """Mask the prompt tokens so that loss is computed on the label only."""
    prompt = build_prompt(template, text)
    prefix = render_chat(tokenizer, prompt)
    completion = f" {label}"
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        completion_ids = completion_ids + [tokenizer.eos_token_id]
    input_ids = (prefix_ids + completion_ids)[:MAX_PROMPT_TOKENS]
    labels = ([-100] * len(prefix_ids) + completion_ids)[:MAX_PROMPT_TOKENS]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


class TokenizedRows:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        width = max(len(item["input_ids"]) for item in features)
        input_ids, attention, labels = [], [], []
        for item in features:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def parse_label(text: str) -> str:
    lowered = text.lower()
    positions = {label: lowered.find(label) for label in LABELS if label in lowered}
    if not positions:
        return "neutral"
    return min(positions, key=positions.get)


def predict_texts(model, tokenizer, template: str, texts: list[str], device: str, batch_size: int = 8) -> list[dict]:
    import torch

    model.eval()
    results = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        prompts = [render_chat(tokenizer, build_prompt(template, text)) for text in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_PROMPT_TOKENS)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model.generate(
                **encoded, max_new_tokens=4, do_sample=False, num_beams=1
            )
        generated = output[:, encoded["input_ids"].shape[1] :]
        for raw in tokenizer.batch_decode(generated, skip_special_tokens=True):
            results.append({"raw": raw.strip()[:80], "pred": parse_label(raw)})
    return results


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def classification_report(gold: list[str], predicted: list[str]) -> dict:
    from sklearn.metrics import classification_report

    return classification_report(
        gold, predicted, labels=list(LABELS), output_dict=True, zero_division=0
    )
