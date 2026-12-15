# FinanceTune --- Technical Architecture

**Version:** 1.0\
**Architecture style:** Modular application with an external training
workflow

## 1. Architecture overview

FinanceTune separates the user-facing dashboard, API, data-processing
logic, model evaluation, and external model-training environment.

The initial MVP should not pretend that a free Colab runtime is a
persistent backend worker. The dashboard generates a training
configuration and notebook; the user runs it in Colab, then imports logs
and artifacts into FinanceTune.

``` text
User
 |
 v
Streamlit Dashboard
 |
 v
FastAPI Backend
 |-------------------|
 v                   v
SQLite Metadata    Local Artifact Storage
 |                   |
 |                   +-- datasets / logs / adapters / evaluations
 |
 v
Dataset + Experiment Services
 |
 +----> Preprocessing / Splitting
 |
 +----> Evaluation / Inference
 |
 v
Training Config + Notebook Export
 |
 v
Google Colab (external GPU session)
 |
 v
Import training outputs and adapter artifacts
```

## 2. Recommended technology stack

  -----------------------------------------------------------------------
  Layer                   Technology              Purpose
  ----------------------- ----------------------- -----------------------
  Language                Python                  Application and ML code

  Dashboard               Streamlit               User interface

  API                     FastAPI                 Backend endpoints

  Data handling           Pandas                  CSV and dataset
                                                  processing

  ML utilities            Scikit-learn            Splitting and
                                                  evaluation

  Model runtime           Hugging Face            Tokenization and model
                          Transformers            loading

  Fine-tuning             PEFT                    LoRA adapters

  Quantization            BitsAndBytes            QLoRA where supported

  Training utilities      TRL (optional)          Training abstractions,
                                                  subject to
                                                  compatibility

  Dataset                 Hugging Face Datasets   Dataset loading

  Metadata database       SQLite                  MVP metadata and
                                                  experiment records

  GPU environment         Google Colab            Free-tier training
                                                  environment

  Version control         Git and GitHub          Source management
  -----------------------------------------------------------------------

Pin package versions and test the complete environment together. Do not
assume that the latest versions of Transformers, PEFT, TRL, and
BitsAndBytes are automatically compatible.

## 3. Dataset and model choices

### Dataset

-   Hugging Face dataset: `takala/financial_phrasebank`
-   Configuration: `sentences_75agree`
-   Task: positive / negative / neutral financial sentiment
    classification.
-   Expected fields include sentence text and a label; inspect the live
    dataset schema and label feature mapping before processing.
-   The 75%-agreement subset is commonly described as approximately
    3,453 examples. Verify the actual loaded count.

**License caution:** The dataset card identifies CC BY-NC-SA 3.0. Review
its terms before redistribution or commercial use.

### Base model candidate

-   Model: `Qwen/Qwen2.5-1.5B-Instruct`
-   Verify its current model card, license, tokenizer, supported
    architecture, and memory requirements before use.
-   The model card has listed Apache 2.0 licensing; verify the current
    version and any applicable notices.

## 4. Training approach

Use parameter-efficient fine-tuning rather than updating every
base-model parameter.

### LoRA

-   Keep base-model weights frozen.
-   Train low-rank adapter weights.
-   Save adapter configuration and weights separately from the base
    model.

### QLoRA

Where hardware and package compatibility permit: - Load the base model
in 4-bit quantized form. - Use NF4 quantization where supported. - Keep
the quantized base model frozen. - Train LoRA adapter parameters.

### Initial experiment settings

These are starting values for experimentation, not guaranteed optimal
settings.

  Parameter                   Initial value
  ------------------------- ---------------
  LoRA rank                              16
  LoRA alpha                             32
  LoRA dropout                         0.05
  Learning rate                      0.0002
  Epochs                                  2
  Per-device batch size                   1
  Gradient accumulation                   8
  Maximum sequence length               256
  Random seed                            42

Validate target modules for the chosen model architecture. Monitor GPU
memory, training loss, validation metrics, and overfitting.

## 5. Data pipeline

1.  Load the selected dataset or uploaded CSV.
2.  Validate schema and required fields.
3.  Inspect missing values, label distribution, and encoding.
4.  Remove exact duplicates using a documented rule.
5.  Verify and map class labels.
6.  Create a stratified 80/10/10 train/validation/test split where class
    counts permit.
7.  Persist split metadata and seed.
8.  Tokenize using the selected model tokenizer.
9.  Train only on the training split.
10. Use validation data for model selection and tuning.
11. Evaluate once on the held-out test set for final reporting.

Do not use test data for training, hyperparameter selection, or prompt
tuning.

## 6. Evaluation design

Evaluate the base model and fine-tuned model using the same held-out
examples and equivalent inference settings.

Required metrics: - Accuracy - Macro precision - Macro recall - Macro
F1 - Per-class precision, recall, and F1 - Confusion matrix

Store: - Dataset and split version. - Base model identifier and
revision, where available. - Adapter identifier/version. - Prompt
template. - Tokenizer and preprocessing settings. - Decoding
parameters. - Metric outputs and evaluation timestamp.

Do not fabricate metrics or imply improvement unless measured.

## 7. Data model

Suggested entities:

  -----------------------------------------------------------------------
  Entity                              Important fields
  ----------------------------------- -----------------------------------
  User                                id, email/username, created_at

  Dataset                             id, owner_id, name, source,
                                      created_at

  DatasetVersion                      id, dataset_id, file_path, schema,
                                      row_count, checksum

  Model                               id, name, provider, revision,
                                      license

  Experiment                          id, owner_id, dataset_version_id,
                                      model_id, status, created_at

  LoRAConfig                          id, experiment_id, rank, alpha,
                                      dropout, target_modules

  TrainingJob                         id, experiment_id, environment,
                                      started_at, completed_at, status

  TrainingMetric                      id, job_id, step, epoch,
                                      train_loss, validation_loss

  Evaluation                          id, experiment_id, split_id,
                                      metrics_json, created_at

  ModelArtifact                       id, experiment_id, artifact_path,
                                      artifact_type, checksum

  Deployment                          id, experiment_id, endpoint_config,
                                      status
  -----------------------------------------------------------------------

For an MVP, a single-user deployment may simplify authentication. Still
keep ownership fields in the schema if multi-user support is a likely
future requirement.

## 8. API design

  Method   Endpoint                     Purpose
  -------- ---------------------------- ---------------------------------------
  GET      `/health`                    Health check
  POST     `/datasets/upload`           Upload dataset
  GET      `/datasets/{id}`             Dataset details
  POST     `/experiments`               Create experiment
  GET      `/experiments/{id}`          Experiment details
  POST     `/training/config`           Save or export training configuration
  POST     `/training/import-results`   Import logs and artifacts
  GET      `/training/{id}/status`      Read recorded training status
  GET      `/evaluation/{id}`           Retrieve evaluation results
  POST     `/predict`                   Run inference

Protect endpoints according to the deployment model. Validate ownership
for every resource in a multi-user deployment.

## 9. Repository structure

``` text
FinanceTune/
├── app/
│   ├── main.py
│   ├── pages/
│   │   ├── dashboard.py
│   │   ├── dataset.py
│   │   ├── training.py
│   │   ├── evaluation.py
│   │   └── model_testing.py
│   └── components/
│       ├── metrics.py
│       └── charts.py
├── backend/
│   ├── main.py
│   ├── routes/
│   │   ├── datasets.py
│   │   ├── experiments.py
│   │   ├── training.py
│   │   └── predictions.py
│   └── database.py
├── training/
│   ├── 01_load_dataset.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_evaluation.ipynb
│   ├── 04_lora_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── preprocess.py
│   ├── models/
│   │   ├── load_model.py
│   │   └── inference.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── utils/
│       └── config.py
├── artifacts/
│   ├── adapters/
│   ├── evaluations/
│   └── logs/
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   └── test_api.py
├── configs/
│   └── training_config.yaml
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

Do not commit datasets, credentials, private model artifacts, or large
generated files unless explicitly intended and permitted.

## 10. Security and reliability requirements

-   Validate file extension, MIME type, size, encoding, and parsed
    content; do not trust filenames.
-   Store uploads outside publicly served directories.
-   Generate server-side filenames and prevent path traversal.
-   Restrict upload size and request body size.
-   Validate all API input with typed schemas and explicit bounds.
-   Keep secrets in environment variables or a secrets manager; never
    commit them.
-   Configure CORS with explicit trusted origins.
-   Use secure headers and secure cookie settings if cookies are used.
-   Add authentication and resource-level authorization before exposing
    multi-user deployments.
-   Rate-limit upload, inference, and expensive operations.
-   Avoid logging raw financial text or secrets unless necessary and
    appropriately protected.
-   Pin dependencies and scan for known vulnerabilities.
-   Apply timeouts and resource limits to model loading and inference.

## 11. Deployment approach

For the initial portfolio MVP: - Run Streamlit and FastAPI locally or
deploy them separately on free-tier services, subject to current service
limits. - Use SQLite for metadata. - Use local persistent storage only
where the hosting environment guarantees persistence. - Keep training in
Colab as a clearly documented external step. - Import artifacts into the
application or store them in a supported artifact repository. - Document
that free hosting and GPU quotas can change.

## 12. Key architectural limitation

Colab is not a persistent training worker. A notebook session may
disconnect, expire, or lose temporary files. The application should
display only the status it can verify. Imported logs should be labelled
as imported results, with their import time and source.
