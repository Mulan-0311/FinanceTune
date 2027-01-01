"""LoRA / QLoRA fine-tuning for FinanceTune.

Usage:
    python train_lora.py --config training_config.yaml --output-dir outputs

Expects the package layout: training_config.yaml and splits/*.csv in the
current directory. Writes the adapter, training log, validation metrics and
test predictions. The test split is only used once, after training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import ft_common as common
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--max-steps", type=int, default=-1, help="Limit steps for a quick check.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the short CPU smoke check (tokenizer, collator, parsing) and exit.",
    )
    args = parser.parse_args()

    if args.smoke:
        import smoke_check

        raise SystemExit(smoke_check.main([]))

    config = common.load_config(args.config)
    lora = config["lora"]
    model_id = config["model"]["id"]
    template = config["prompt"]["template"]
    seed = int(lora["seed"])
    common.set_seed(seed)

    train = pd.read_csv("splits/train.csv")
    valid = pd.read_csv("splits/validation.csv")
    test = pd.read_csv("splits/test.csv")
    assert set(train["id"]).isdisjoint(set(test["id"])), "test rows leaked into the training split"
    assert len(test) > 0

    tokenizer = common.load_tokenizer(model_id)
    model, device = common.load_model(model_id, lora["mode"])

    from peft import (LoraConfig, get_peft_model,
                      prepare_model_for_kbit_training)

    if lora["mode"] == "qlora":
        model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    available = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing = [module for module in lora["target_modules"] if module not in available]
    if missing:
        print(f"Warning: these target modules were not found in the model: {missing}")

    peft_config = LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora["target_modules"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    def rows(frame: pd.DataFrame) -> common.TokenizedRows:
        items = []
        for _, row in frame.iterrows():
            item = common.tokenize_example(tokenizer, template, str(row["text"]), str(row["label"]))
            if all(token == -100 for token in item["labels"]):
                continue
            items.append(item)
        return common.TokenizedRows(items)

    train_data = rows(train)
    valid_data = rows(valid)
    if len(train_data) == 0:
        raise SystemExit("No usable training rows. Check the splits and the tokenizer length.")

    from transformers import Trainer, TrainingArguments

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(lora["batch_size"])
    grad_accum = int(lora["gradient_accumulation"])
    steps_per_epoch = max(1, math.ceil(len(train_data) / (batch_size * grad_accum)))

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(batch_size, 2),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(lora["learning_rate"]),
        num_train_epochs=float(lora["epochs"]),
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
        report_to=[],
        fp16=device == "cuda",
        max_steps=args.max_steps,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=valid_data,
        data_collator=common.PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_rows = []
    for entry in trainer.state.log_history:
        if "step" not in entry:
            continue
        log_rows.append(
            {
                "step": entry.get("step"),
                "epoch": entry.get("epoch"),
                "train_loss": entry.get("loss"),
                "validation_loss": entry.get("eval_loss"),
                "learning_rate": entry.get("learning_rate"),
            }
        )
    log_frame = pd.DataFrame(log_rows, columns=["step", "epoch", "train_loss", "validation_loss", "learning_rate"])
    log_frame.to_csv(output_dir / "training_log.csv", index=False)

    eval_metrics = trainer.evaluate()
    (output_dir / "validation_metrics.json").write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")

    predictions = common.predict_texts(
        model, tokenizer, template, test["text"].astype(str).tolist(), device
    )
    prediction_rows = []
    for (_, row), result in zip(test.iterrows(), predictions):
        prediction_rows.append(
            {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "gold": str(row["label"]),
                "pred": result["pred"],
                "raw": result["raw"],
            }
        )
    common.write_jsonl(output_dir / "test_predictions.jsonl", prediction_rows)
    report = common.classification_report(
        [row["gold"] for row in prediction_rows], [row["pred"] for row in prediction_rows]
    )
    (output_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Adapter saved to {adapter_dir}")
    print(f"Training log rows: {len(log_frame)} for {steps_per_epoch} step(s) per epoch")
    print(f"Test predictions: {len(prediction_rows)}")


if __name__ == "__main__":
    main()
