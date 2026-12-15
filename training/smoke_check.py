"""CPU smoke check for the FinanceTune training helpers.

Usage:
    python smoke_check.py

This runs in a few seconds on a CPU and needs no GPU and no model download.
It checks the parts that a full training run would only test after a long
startup:

1. Tokenization and loss masking (`ft_common.tokenize_example`).
2. Batch padding (`ft_common.PadCollator`).
3. Label parsing from generated text (`ft_common.parse_label`).
4. Generation on a tiny random model (`ft_common.predict_texts`).
5. One Trainer step with a LoRA adapter, then adapter save and reload.

The tiny model has random weights, so its output text is meaningless. The
check only proves that the code paths run and that labels parse. It is not a
quality result and must not be reported as one.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import ft_common as common

CHAT_TEMPLATE = "<|user|>{content}<|end|><|assistant|>"


class ToyTokenizer:
    """Small character-level tokenizer with the API that ft_common uses."""

    chat_template = CHAT_TEMPLATE
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1

    def __init__(self) -> None:
        self.vocab = {"<pad>": 0, "<eos>": 1, "<|user|>": 2, "<|end|>": 3, "<|assistant|>": 4}
        for code in range(32, 127):
            self.vocab.setdefault(chr(code), len(self.vocab))
        self.inverse = {index: token for token, index in self.vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode(self, text: str) -> list[int]:
        return [self.vocab[char] for char in text if char in self.vocab]

    def __call__(
        self,
        text,
        add_special_tokens: bool = False,
        return_tensors: str | None = None,
        padding: bool = False,
        truncation: bool = False,
        max_length: int = 2048,
    ):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        rows = [self._encode(item) for item in texts]
        if truncation:
            rows = [row[:max_length] for row in rows]
        if single and return_tensors is None:
            return {"input_ids": rows[0], "attention_mask": [1] * len(rows[0])}

        width = max(len(row) for row in rows)
        ids = [row + [self.pad_token_id] * (width - len(row)) for row in rows]
        mask = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
        if return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": mask}

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        text = "".join(
            f"<|user|>{message['content']}<|end|>" for message in messages
        )
        if add_generation_prompt:
            text += "<|assistant|>"
        return text

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        chars = []
        for index in list(ids):
            token = self.inverse.get(int(index), "")
            if skip_special_tokens and token.startswith("<"):
                continue
            chars.append(token)
        return "".join(chars)

    def batch_decode(self, sequences, skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in sequences]


def toy_model(tokenizer: ToyTokenizer):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    model = Qwen2ForCausalLM(config)
    model.config.use_cache = False
    return model


def check_tokenization(tokenizer) -> None:
    item = common.tokenize_example(tokenizer, "{text}", "Revenue fell 4%.", "negative")
    assert len(item["input_ids"]) == len(item["labels"]) == len(item["attention_mask"])
    masked = [label for label in item["labels"] if label == -100]
    trained = [label for label in item["labels"] if label != -100]
    assert masked, "the prompt tokens must be masked"
    assert trained, "the label tokens must keep their loss"
    assert item["labels"][: len(masked)] == [-100] * len(masked)
    assert trained[-1] == tokenizer.eos_token_id, "the completion must end with the EOS token"
    print(f"OK tokenization: {len(masked)} masked prompt tokens, {len(trained)} trained tokens")


def check_collator(tokenizer) -> None:
    short = common.tokenize_example(tokenizer, "{text}", "Profit rose.", "positive")
    long = common.tokenize_example(tokenizer, "{text}", "Revenue fell 4% on weak demand.", "negative")
    batch = common.PadCollator(tokenizer.pad_token_id)([short, long])
    width = max(len(short["input_ids"]), len(long["input_ids"]))
    assert batch["input_ids"].shape == (2, width)
    assert batch["labels"].shape == (2, width)
    short_width = len(short["input_ids"])
    assert int(batch["attention_mask"][0].sum()) == short_width
    if short_width < width:
        assert int(batch["attention_mask"][0][short_width:].sum()) == 0, "padding must be masked"
        assert int((batch["labels"][0][short_width:] == -100).sum()) == width - short_width
    assert batch["input_ids"].dtype.is_floating_point is False
    print(f"OK collator: padded to width {width}, labels and attention mask aligned")


def check_parsing() -> None:
    cases = {
        "positive": "positive",
        " Negative.": "negative",
        "neutral": "neutral",
        "The answer is: positive.": "positive",
        "neutral or positive": "neutral",
        "I cannot tell": "neutral",
    }
    for raw, expected in cases.items():
        got = common.parse_label(raw)
        assert got == expected, f"parse_label({raw!r}) returned {got!r}, expected {expected!r}"
    print(f"OK parsing: {len(cases)} cases")


def check_generation(tokenizer) -> None:
    model = toy_model(tokenizer)
    texts = ["Profit rose 4%.", "The company cut its outlook."]
    results = common.predict_texts(model, tokenizer, "{text}", texts, "cpu", batch_size=2)
    assert len(results) == len(texts)
    for result in results:
        assert result["pred"] in common.LABELS, result
        assert isinstance(result["raw"], str)
    print(f"OK generation: {len(results)} predictions on a tiny random model")


def check_trainer(tokenizer, workdir: Path) -> None:
    from transformers import Trainer, TrainingArguments

    from peft import LoraConfig, PeftModel, get_peft_model

    rows = common.TokenizedRows(
        [
            common.tokenize_example(tokenizer, "{text}", "Profit rose 4%.", "positive"),
            common.tokenize_example(tokenizer, "{text}", "Revenue fell.", "negative"),
        ]
    )
    model = toy_model(tokenizer)
    peft_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, peft_config)

    args = TrainingArguments(
        output_dir=str(workdir / "checkpoints"),
        per_device_train_batch_size=2,
        learning_rate=5e-3,
        max_steps=1,
        logging_steps=1,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
        fp16=False,
        use_cpu=True,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=rows,
        data_collator=common.PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert losses, "the Trainer step logged no loss"
    loss = float(losses[-1])

    adapter_dir = workdir / "adapter"
    model.save_pretrained(str(adapter_dir))
    assert (adapter_dir / "adapter_config.json").exists(), "the adapter config was not saved"
    assert any(name.startswith("adapter_model") for name in [p.name for p in adapter_dir.iterdir()]), (
        "the adapter weights were not saved"
    )

    reloaded = PeftModel.from_pretrained(toy_model(tokenizer), str(adapter_dir))
    assert reloaded is not None
    print(f"OK trainer: 1 LoRA step with loss {loss:.4f}, adapter saved and reloaded")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU smoke check for the training helpers.")
    parser.add_argument(
        "--without-trainer",
        action="store_true",
        help="Skip the LoRA Trainer step. Use this if accelerate is not installed.",
    )
    args = parser.parse_args(argv)

    try:
        import torch
        import transformers
        import peft
    except ImportError as exc:
        print(f"Cannot run the smoke check: {exc}\nInstall requirements-ml.txt first.")
        return 2
    print(
        f"torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, "
        f"device cpu"
    )

    tokenizer = ToyTokenizer()
    with tempfile.TemporaryDirectory() as folder:
        check_tokenization(tokenizer)
        check_collator(tokenizer)
        check_parsing()
        check_generation(tokenizer)
        if args.without_trainer:
            print("SKIP trainer: --without-trainer")
        else:
            check_trainer(tokenizer, Path(folder))
    print("Smoke check passed. This proves the code runs, not that a trained model is good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
