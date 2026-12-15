"""Evaluate the base model or a LoRA adapter on the frozen test split.

Usage:
    python evaluate_model.py --config training_config.yaml --model base
    python evaluate_model.py --config training_config.yaml --model lora --adapter outputs/adapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import ft_common as common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training_config.yaml")
    parser.add_argument("--model", choices=["base", "lora"], default="base")
    parser.add_argument("--adapter", default="outputs/adapter")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = common.load_config(args.config)
    model_id = config["model"]["id"]
    template = config["prompt"]["template"]
    test = pd.read_csv("splits/test.csv")

    tokenizer = common.load_tokenizer(model_id)
    model, device = common.load_model(model_id, "lora")

    if args.model == "lora":
        from peft import PeftModel

        adapter_dir = Path(args.adapter)
        if not (adapter_dir / "adapter_config.json").exists():
            raise SystemExit(f"No adapter_config.json in {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    results = common.predict_texts(model, tokenizer, template, test["text"].astype(str).tolist(), device)
    rows = []
    for (_, row), result in zip(test.iterrows(), results):
        rows.append(
            {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "gold": str(row["label"]),
                "pred": result["pred"],
                "raw": result["raw"],
            }
        )

    output_dir = Path(args.output_dir or f"outputs_{args.model}")
    output_dir.mkdir(parents=True, exist_ok=True)
    common.write_jsonl(output_dir / f"{args.model}_test_predictions.jsonl", rows)

    report = common.classification_report(
        [row["gold"] for row in rows], [row["pred"] for row in rows]
    )
    report["model_kind"] = args.model
    report["test_rows"] = len(rows)
    (output_dir / f"{args.model}_test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(rows)} predictions to {output_dir}")


if __name__ == "__main__":
    main()
