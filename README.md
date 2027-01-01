<div align="center">

```
███████╗██╗███╗   ██╗ █████╗ ███╗   ██╗ ██████╗███████╗████████╗██╗   ██╗███╗   ██╗███████╗
██╔════╝██║████╗  ██║██╔══██╗████╗  ██║██╔════╝██╔════╝╚══██╔══╝██║   ██║████╗  ██║██╔════╝
█████╗  ██║██╔██╗ ██║███████║██╔██╗ ██║██║     █████╗     ██║   ██║   ██║██╔██╗ ██║█████╗
██╔══╝  ██║██║╚██╗██║██╔══██║██║╚██╗██║██║     ██╔══╝     ██║   ██║   ██║██║╚██╗██║██╔══╝
██║     ██║██║ ╚████║██║  ██║██║ ╚████║╚██████╗███████╗   ██║   ╚██████╔╝██║ ╚████║███████╗
╚═╝     ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝  ╚═══╝ ╚═════╝╚══════╝   ╚═╝    ╚═════╝ ╚═╝  ╚═══╝╚══════╝
```

<img src="https://img.shields.io/badge/FinanceTune-LoRA_Fine--tuning-00d4ff?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/Financial-Sentiment-ff3366?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Open-Source-00ff88?style=for-the-badge"/>

<br/>

### FinanceTune: LoRA fine-tuning pipeline for financial sentiment

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-Optional-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

FinanceTune is a workspace for the full fine-tuning loop on a domain dataset:

1. Upload and validate a labelled CSV (or load the Financial PhraseBank sample).
2. Clean the data and create a reproducible stratified 80/10/10 split.
3. Configure a LoRA or QLoRA run for a supported base model.
4. Export a package with the frozen splits, the config, a training script and a Colab notebook.
5. Train in an external GPU session.
6. Import the log, the adapter and the prediction files.
7. Compare base and fine-tuned metrics on the same held-out test split.
8. Export the adapter and use the inference API.

The first task is three-class financial sentiment: positive, negative, neutral.

FinanceTune is an engineering workspace, not an investment tool. It gives no
financial advice, does not predict stock prices, and makes no accuracy claim
until you measure one.

---

## Table of Contents

- [What is real and what is external](#what-is-real-and-what-is-external)
- [Layout](#layout)
- [Setup](#setup)
- [Run](#run)
- [Use the sample dataset](#use-the-sample-dataset)
- [Train in Colab](#train-in-colab)
- [Evaluation rules](#evaluation-rules)
- [API](#api)
- [Tests](#tests)
- [Limits and risks](#limits-and-risks)
- [Screenshots](#screenshots)

---

## What is real and what is external

- Real: dataset validation, cleaning, splitting, checksums, LoRA parameter
  checks, config snapshots, log import, metric calculation, comparison and
  adapter packaging.
- External: model training and model inference. Training runs in Colab or
  another GPU environment. FinanceTune shows imported results only, with the
  import time and the data source. It does not pretend that a Colab session is
  a live worker.
- Honest empty states: with no imported log there is no loss curve. With no
  model runtime there is no prediction.

---

## Layout

```
app/            Streamlit dashboard (views + shared components)
backend/        FastAPI app, routes and request schemas
src/
  data/         CSV loading, validation, cleaning, splitting
  models/       Optional Hugging Face inference runtime
  evaluation/   Metrics and comparison
  services/     Dataset, experiment, training, evaluation logic
  training/     Notebook builder
  utils/        Configuration and paths
training/       train_lora.py, evaluate_model.py, smoke_check.py, notebook helpers
tests/          Data, preprocessing and API tests
configs/        Example training configuration
data/           Bundled Financial PhraseBank sample
artifacts/      Datasets, adapters, logs, evaluations, packages (generated)
```

---

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dashboard and API run without PyTorch. Install `requirements-ml.txt` only
where you want local inference or training.

---

## Run

```bash
# Dashboard (default port 8501; use 3000 for the preview panel)
streamlit run app/main.py --server.port 3000 --server.address 0.0.0.0

# API (port 8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

The dashboard calls the service layer directly, so it works when the API is
not running. The API exposes the same operations for other clients.

`.streamlit/config.toml` holds the theme and the server limits. It disables
Streamlit's browser-side CORS and XSRF checks because the dashboard normally
runs behind a proxy that rewrites the request origin. Keep the dashboard
behind an authenticating proxy; do not expose it directly.

Settings come from environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FINANCETUNE_DB` | `data/financetune.db` | SQLite metadata file |
| `FINANCETUNE_DATA` | `data/` | Sample dataset location |
| `FINANCETUNE_ARTIFACTS` | `artifacts/` | Uploads, splits, adapters, logs |
| `FINANCETUNE_CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed API origins |

---

## Use the sample dataset

Open Datasets, then press **Load sample dataset**. The file is the real
Financial PhraseBank 1.0 `Sentences_75Agree.txt` content converted to CSV:
3,453 rows (2,146 neutral, 887 positive, 420 negative), license
CC BY-NC-SA 3.0. It is for non-commercial use.

---

## Train in Colab

1. Create an experiment in the dashboard.
2. Download the training package (Model Export or the experiment panel).
3. Open the notebook with a T4 GPU runtime.
4. Upload the package zip and run all cells.
5. Download the adapter zip, `training_log.csv`, `outputs/test_predictions.jsonl`
   and `outputs_base/base_test_predictions.jsonl`.
6. Import the log and the adapter on the Training page.
7. Import both prediction files on the Evaluation page.

Manual alternative:

```bash
pip install -r requirements-ml.txt
python training/smoke_check.py          # CPU only, a few seconds
python training/train_lora.py --config training_config.yaml --output-dir outputs
python training/evaluate_model.py --config training_config.yaml --model base
```

---

## Evaluation rules

- Both models use the same test rows, the same prompt and the same decoding.
- The import checks every prediction id against the frozen test split and
  rejects missing, extra or relabelled rows.
- Each evaluation stores the dataset version, the split id, the test checksum,
  the model version, the prompt and the decoding settings.
- The comparison is refused if the two evaluations use different test sets.

---

## API

`GET /health`, `GET /models`, `POST /datasets/upload`, `POST /datasets/sample`,
`GET /datasets`, `GET /datasets/{id}`, `GET /datasets/versions/{id}/preview`,
`POST /datasets/versions/{id}/preprocess`, `POST /experiments`,
`GET /experiments`, `GET /experiments/{id}`, `PUT /experiments/{id}/lora-config`,
`POST /training/config`, `POST /training/import-results`,
`GET /training/{job_id}/status`, `POST /evaluation/import`,
`POST /evaluation/run`, `GET /evaluation/{id}`,
`GET /experiments/{id}/comparison`, `POST /predict`.

Download endpoints: `GET /experiments/{id}/training-config`,
`GET /experiments/{id}/notebook`, `GET /experiments/{id}/package`.

`POST /predict` returns 503 when the model runtime is not installed. It does not
return a made-up label.

---

## Tests

```bash
pytest
```

The tests cover CSV validation, duplicate removal, stratified splits,
reproducibility, API error paths, adapter import safety, evaluation provenance
and comparison.

---

## Limits and risks

- The dataset is small. Metrics can be unstable.
- Colab runtimes expire and lose temporary files. Download artifacts.
- QLoRA needs a CUDA GPU and compatible BitsAndBytes. Pin the versions.
- Free hosting quotas change.
- No authentication in this single-user build. Add authentication and
  resource-level authorization before a multi-user deployment.

---

## Screenshots

### Dashboard

<div align="center">
  <img src="assets/screenshots/dashboard.png" alt="FinanceTune Dashboard" width="90%"/>
</div>

### Datasets

<div align="center">
  <img src="assets/screenshots/datasets.png" alt="FinanceTune Datasets" width="90%"/>
</div>

### Experiments

<div align="center">
  <img src="assets/screenshots/experiments.png" alt="FinanceTune Experiments" width="90%"/>
</div>

### Training

<div align="center">
  <img src="assets/screenshots/training.png" alt="FinanceTune Training" width="90%"/>
</div>

### Evaluation

<div align="center">
  <img src="assets/screenshots/evaluation.png" alt="FinanceTune Evaluation" width="90%"/>
</div>

### Model Playground

<div align="center">
  <img src="assets/screenshots/model-playground.png" alt="FinanceTune Model Playground" width="90%"/>
</div>


## API Documentation

See [API docs](http://localhost:8000/docs) when running the backend server.
