"""Build a self-contained Colab notebook for one experiment."""

from __future__ import annotations

import json

INSTALL = """%pip install -q transformers==5.27.1 peft==0.22.0 accelerate==1.16.0
# Colab already has a CUDA build of torch. Do not replace it.
# QLoRA also needs: %pip install -q bitsandbytes
"""

SETUP = """from google.colab import files
print("Upload the experiment package zip (it contains splits/ and training_config.yaml).")
uploaded = files.upload()  # choose {experiment_id}_package.zip
import zipfile, io, os
name = next(iter(uploaded))
zipfile.ZipFile(io.BytesIO(uploaded[name])).extractall("/content/financetune_package")
os.chdir("/content/financetune_package")
print(sorted(os.listdir(".")))
"""


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build_notebook(config: dict, experiment_id: str) -> dict:
    dataset = config["dataset"]
    lora = config["lora"]
    model = config["model"]
    prompt = config["prompt"]["template"]
    method = "QLoRA (4-bit NF4)" if lora["mode"] == "qlora" else "LoRA"
    cells = [
        _md(
            f"# FinanceTune: {method} fine-tuning\n\n"
            f"- Experiment: `{experiment_id}`\n"
            f"- Base model: `{model['id']}`\n"
            f"- Dataset: `{dataset['name']}` with {dataset['split_counts']['train']} training rows\n"
            f"- Test split checksum: `{config['experiment']['test_checksum'][:16]}`\n\n"
            "Runtime: choose a GPU runtime (T4 is enough for QLoRA on a 1.5B model).\n"
            "This notebook trains only on the training split. The test split is used once, "
            "at the end, for reporting.\n"
        ),
        _md(
            "## 1. Install pinned packages\nCompatibility between Transformers, PEFT, TRL and BitsAndBytes is version-specific. Keep these pins."
        ),
        _code(INSTALL),
        _md(
            "## 2. Upload the experiment package\nDownload it from FinanceTune under Model Export."
        ),
        _code(SETUP.replace("{experiment_id}", experiment_id)),
        _md(
            "## 3. Smoke check on CPU\n"
            "This checks tokenization, the batch collator and label parsing. It takes a few "
            "seconds and needs no GPU. A failure here means the training run would fail too."
        ),
        _code("!python smoke_check.py\n"),
        _md("## 4. Load the frozen splits and settings"),
        _code(
            "import json, yaml, pandas as pd\n"
            "config = yaml.safe_load(open('training_config.yaml'))\n"
            "train = pd.read_csv('splits/train.csv')\n"
            "valid = pd.read_csv('splits/validation.csv')\n"
            "test = pd.read_csv('splits/test.csv')\n"
            "print(train.shape, valid.shape, test.shape)\n"
            "print(train['label'].value_counts())\n"
            "assert set(train['id']).isdisjoint(set(test['id'])), 'test rows leaked into train'\n"
        ),
        _md(
            "## 5. Prompt format\n"
            "Both models use this prompt so that the comparison is fair.\n\n"
            "```text\n" + prompt + "\n```"
        ),
        _code(
            "PROMPT = " + json.dumps(prompt) + "\n"
            "def to_text(row):\n"
            "    return PROMPT.replace('{text}', str(row['text'])) + ' ' + str(row['label'])\n"
        ),
        _md(
            "## 6. Train the adapter\nThis writes `adapter/`, `training_log.csv`, `validation_metrics.json` and `test_predictions.jsonl`."
        ),
        _code(
            "!python train_lora.py --config training_config.yaml --output-dir outputs\n"
        ),
        _md("## 7. Inspect the loss curve"),
        _code(
            "log = pd.read_csv('outputs/training_log.csv')\n"
            "print(log.tail())\n"
            "try:\n"
            "    import matplotlib.pyplot as plt\n"
            "    loss = log.dropna(subset=['train_loss'])\n"
            "    plt.plot(loss['step'], loss['train_loss'], label='train loss')\n"
            "    valid_loss = log.dropna(subset=['validation_loss'])\n"
            "    if len(valid_loss):\n"
            "        plt.plot(valid_loss['step'], valid_loss['validation_loss'], label='validation loss')\n"
            "    plt.xlabel('step'); plt.ylabel('loss'); plt.legend(); plt.show()\n"
            "except ImportError:\n"
            "    print('matplotlib is not installed')\n"
        ),
        _md(
            "## 8. Evaluate the base model on the same test split\n"
            "Run this after training. It uses the same prompt and decoding settings."
        ),
        _code(
            "!python evaluate_model.py --config training_config.yaml --model base --output-dir outputs_base\n"
        ),
        _md(
            "## 9. Download the results\n"
            "Upload `adapter_upload.zip`, `training_log.csv` and both prediction files to FinanceTune."
        ),
        _code(
            "import shutil\n"
            "shutil.make_archive('adapter_upload', 'zip', 'outputs/adapter')\n"
            "from google.colab import files\n"
            "for name in ['adapter_upload.zip', 'outputs/training_log.csv',\n"
            "             'outputs/test_predictions.jsonl',\n"
            "             'outputs_base/base_test_predictions.jsonl']:\n"
            "    try:\n"
            "        files.download(name)\n"
            "    except Exception as exc:\n"
            "        print('Could not download', name, exc)\n"
        ),
        _md(
            "## Notes\n"
            "- Colab runtimes are temporary. Download the artifacts before the session ends.\n"
            "- Do not tune on the test split.\n"
            "- The saved metrics are only valid for this exact test checksum.\n"
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
