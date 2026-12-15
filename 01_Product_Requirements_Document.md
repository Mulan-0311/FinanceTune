# FinanceTune --- Product Requirements Document (PRD)

**Version:** 1.0\
**Status:** Project specification\
**Product:** FinanceTune

## 1. Product overview

FinanceTune is an end-to-end platform for fine-tuning finance-focused
language models using parameter-efficient techniques such as LoRA and
QLoRA. It is intended to make a practical fine-tuning workflow
accessible to beginners, AI/ML engineers, and developers using free or
low-cost tools.

The initial MVP focuses on **financial sentiment classification** with
three labels: positive, negative, and neutral. It is a machine-learning
engineering and experimentation platform, not an investment-advice or
stock-prediction product.

## 2. Problem statement

Fine-tuning a language model typically requires knowledge of data
preparation, model selection, GPU configuration, training, evaluation,
and deployment. These steps are often fragmented across notebooks and
tools, making the process difficult to reproduce and understand.

FinanceTune brings these activities into one guided workflow, with clear
experiment configuration, training-result tracking, evaluation, and
model export.

## 3. Target users

-   **Beginners:** need a guided workflow and understandable
    explanations.
-   **AI/ML engineers:** need control over datasets, model settings,
    experiments, and evaluation.
-   **Developers:** need a reusable model artifact and an inference API.

## 4. Goals

1.  Allow users to upload and validate a labelled financial-text
    dataset.
2.  Provide dataset inspection and preprocessing.
3.  Support selection of a compatible base model.
4.  Generate a reproducible LoRA/QLoRA training configuration.
5.  Support training through a free GPU environment such as Google
    Colab.
6.  Import and inspect training logs and results.
7.  Compare base and fine-tuned model performance on the same held-out
    test set.
8.  Export and reload fine-tuned adapter artifacts.
9.  Provide an inference API and a simple model playground.
10. Document setup, limitations, and reproducibility.

## 5. Non-goals for the MVP

-   Financial or investment advice.
-   Stock-price forecasting or trading recommendations.
-   Guaranteed model accuracy or performance improvement.
-   A managed, always-on GPU training service.
-   Multi-tenant enterprise access control in the first release.
-   Real-time integration with brokerage or banking accounts.

## 6. Primary user journey

1.  Open the dashboard and create an experiment.
2.  Upload a CSV dataset or select the supported sample dataset.
3.  Validate required columns and inspect class distribution.
4.  Remove exact duplicates and prepare stratified train/validation/test
    splits.
5.  Select the base model and configure LoRA parameters.
6.  Export or launch the training notebook in the supported GPU
    environment.
7.  Import the resulting logs, metrics, and adapter artifact.
8.  Review evaluation metrics and compare base vs. fine-tuned results.
9.  Test example inputs in the playground.
10. Export the adapter and use the inference API.

## 7. MVP functional requirements

### 7.1 Dataset management

-   Accept CSV uploads.
-   Validate file type, file size, encoding, required columns, missing
    values, and label values.
-   Preview rows and column names.
-   Display class distribution and dataset summary.
-   Detect exact duplicate records.
-   Allow the user to map source columns to text and label fields.
-   Preserve the original upload and record preprocessing actions.

### 7.2 Preprocessing

-   Normalize whitespace without silently changing meaning.
-   Handle missing or empty text according to explicit user choices.
-   Map class IDs to readable labels using verified dataset metadata.
-   Split data using stratification where possible.
-   Record random seed and split proportions.
-   Prevent test-set leakage into training or validation.

### 7.3 Model selection

-   Show supported base models, model size, license, and hardware
    considerations.
-   Validate compatibility between model architecture and training
    configuration.
-   Display model and tokenizer identifiers clearly.

### 7.4 Training configuration

-   Configure LoRA rank, alpha, dropout, learning rate, epochs, batch
    size, gradient accumulation, and maximum sequence length.
-   Validate parameter ranges and incompatible combinations.
-   Save a configuration snapshot for every experiment.
-   Provide a reproducible notebook/config export.

### 7.5 Training monitor and result import

-   Display imported training logs and metrics.
-   Show loss curves when valid log data exists.
-   Show the last synchronization/import time.
-   Distinguish actual live status from imported or stale status.
-   Do not claim that Colab training is live unless a real integration
    provides that status.

### 7.6 Evaluation

-   Evaluate base and fine-tuned models on the same held-out test set.
-   Use identical prompts, preprocessing, and decoding settings.
-   Report accuracy, macro precision, macro recall, macro F1, per-class
    metrics, and confusion matrix.
-   Display sample predictions and errors.
-   Clearly identify the evaluation dataset version and model versions.

### 7.7 Model export and inference

-   Export adapter files and configuration.
-   Provide instructions to reload the adapter with its base model.
-   Provide a prediction endpoint.
-   Validate request schema and input length.
-   Return predicted label and, where supported, class scores.
-   Include model/version metadata in responses.

## 8. User stories

-   As a beginner, I want guided dataset validation so that I can
    identify problems before training.
-   As an ML engineer, I want to configure LoRA parameters so that I can
    run controlled experiments.
-   As a developer, I want to export a model adapter so that I can reuse
    it outside the dashboard.
-   As an evaluator, I want base and fine-tuned results on the same test
    set so that the comparison is meaningful.
-   As a user, I want clear training status so that I can distinguish
    current results from stale imports.

## 9. Success metrics

-   A valid dataset can be uploaded and inspected successfully.
-   Invalid schemas produce actionable validation errors.
-   An experiment stores its dataset version and full training
    configuration.
-   A training run can be completed externally and its outputs imported.
-   Evaluation produces the defined metrics on a held-out test set.
-   An exported adapter can be reloaded for inference.
-   API tests cover valid and invalid requests.
-   Documentation allows a new developer to set up and run the project.

No performance-improvement claim should be made until supported by
reproducible evaluation results.

## 10. Data and model starting points

**Dataset:** `takala/financial_phrasebank`, configuration
`sentences_75agree`.\
**Task:** three-class financial sentiment classification.\
**Fields:** verify the dataset's actual feature schema and label mapping
before use.\
**Split:** recommended stratified 80/10/10 split, random seed 42, after
duplicate handling.

The selected subset is approximately 3,453 examples; verify the current
dataset revision and resulting row count during data loading.

**Base model candidate:** `Qwen/Qwen2.5-1.5B-Instruct`. Verify
model-card details, compatibility, and hardware requirements before
training.

## 11. Constraints and risks

-   Free GPU availability and session duration are not guaranteed.
-   Colab runtimes are ephemeral; artifacts must be saved and downloaded
    or uploaded to persistent storage.
-   Small datasets can lead to overfitting and unstable metrics.
-   Quantization and training support depend on the actual GPU, package
    versions, and model architecture.
-   Dataset licensing must be reviewed before redistribution or
    commercial use.
-   Model output can be wrong or overconfident; it must not be presented
    as financial advice.

## 12. Definition of done

The MVP is complete when a user can: - Upload and validate a dataset. -
Preview and preprocess data. - Create a reproducible stratified split. -
Configure a supported LoRA training run. - Run training in the
documented external GPU workflow. - Import training outputs and logs. -
Compare base and fine-tuned model performance. - Export and reload the
adapter. - Use the inference API. - Run the documented tests and follow
the setup guide.

## 13. Open decisions

-   Final supported upload size and accepted encodings.
-   Whether the first release supports only one dataset schema or
    flexible column mapping.
-   Exact model support matrix based on available hardware.
-   Whether authentication is required for the initial single-user
    deployment.
-   Hosting target for the API and dashboard.
