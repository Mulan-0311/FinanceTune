# FinanceTune --- Development Roadmap

**Version:** 1.0\
**Approach:** Incremental MVP delivery using free tools

## 1. Delivery strategy

Build and validate the project in small phases. Complete the data and
model workflow before polishing the dashboard. Keep every phase runnable
and documented.

## 2. Phases and deliverables

### Phase 1 --- Project foundation

**Tasks** - Create the GitHub repository. - Set up the Python
environment. - Create the proposed directory structure. - Add dependency
and environment documentation. - Add `.gitignore`, license notices, and
basic project README. - Create a health-check endpoint.

**Deliverable:** A clean project skeleton that runs locally.

### Phase 2 --- Dataset ingestion and validation

**Tasks** - Load the Financial PhraseBank `sentences_75agree` subset. -
Inspect the actual dataset schema, label feature, and license. -
Implement CSV upload and schema validation. - Add row preview and
class-distribution summary. - Handle missing values and exact
duplicates. - Implement stratified train/validation/test splitting. -
Persist split seed and dataset metadata.

**Deliverable:** Reproducible, validated dataset pipeline.

### Phase 3 --- Baseline model

**Tasks** - Load the selected base model and tokenizer. - Define the
financial sentiment prompt or classification format. - Run baseline
inference on validation and test data. - Calculate accuracy, macro
precision, macro recall, macro F1, per-class metrics, and confusion
matrix. - Save baseline predictions and evaluation metadata.

**Deliverable:** Baseline evaluation that can be reproduced.

### Phase 4 --- LoRA/QLoRA fine-tuning

**Tasks** - Confirm GPU availability and package compatibility. -
Implement LoRA configuration. - Add optional QLoRA loading when
supported. - Train in Google Colab. - Save adapter weights, adapter
configuration, tokenizer/model metadata, and logs. - Record training
configuration and random seed.

**Deliverable:** A fine-tuned adapter and traceable training outputs.

### Phase 5 --- Evaluation and comparison

**Tasks** - Reload the base model and fine-tuned adapter. - Evaluate
both using the same held-out test examples and equivalent inference
settings. - Generate metric tables and confusion matrices. - Inspect
representative errors. - Record evaluation provenance and model
versions.

**Deliverable:** Honest base-vs-fine-tuned comparison.

### Phase 6 --- Dashboard and API integration

**Tasks** - Build dashboard navigation. - Implement dataset manager and
preview. - Implement experiment creation and training configuration
screens. - Add training-result import. - Display imported logs and
metrics. - Add evaluation and model-comparison screens. - Add model
playground. - Connect the FastAPI endpoints.

**Deliverable:** End-to-end dashboard workflow.

### Phase 7 --- Export, deployment, and documentation

**Tasks** - Export adapter artifacts. - Verify adapter reload from a
clean environment. - Implement and test inference endpoint. - Deploy
dashboard/API where free-tier limits permit. - Document environment
variables and deployment steps. - Add limitations, license notices, and
usage examples.

**Deliverable:** Reusable portfolio-ready application.

### Phase 8 --- Testing and launch review

**Tasks** - Run unit and API tests. - Test invalid files and malformed
requests. - Test large inputs and resource limits. - Review
authentication and authorization for the selected deployment. - Review
CORS, headers, cookies, secrets, and dependency versions. - Confirm that
no sensitive data is exposed in logs or error responses. - Verify setup
instructions from a clean checkout.

**Deliverable:** Tested release candidate and launch checklist.

## 3. Suggested task checklist

### Foundation

-   [ ] Create repository and initial README.
-   [ ] Add Python environment setup.
-   [ ] Add requirements file with tested versions.
-   [ ] Add `.gitignore`.
-   [ ] Add health endpoint.

### Data

-   [ ] Load source dataset.
-   [ ] Verify schema and label mapping.
-   [ ] Validate uploaded CSV.
-   [ ] Preview dataset.
-   [ ] Report class distribution.
-   [ ] Handle missing values.
-   [ ] Remove exact duplicates.
-   [ ] Create stratified splits.
-   [ ] Save dataset/split metadata.

### Modeling

-   [ ] Load tokenizer and base model.
-   [ ] Establish baseline.
-   [ ] Verify LoRA target modules.
-   [ ] Configure LoRA.
-   [ ] Configure QLoRA when supported.
-   [ ] Run training notebook.
-   [ ] Save adapter and logs.
-   [ ] Verify adapter reload.

### Evaluation

-   [ ] Evaluate base model.
-   [ ] Evaluate fine-tuned model.
-   [ ] Use the same test set and inference settings.
-   [ ] Calculate required metrics.
-   [ ] Generate confusion matrix.
-   [ ] Review class-level errors.
-   [ ] Save evaluation metadata.

### Application

-   [ ] Build dashboard.
-   [ ] Build dataset manager.
-   [ ] Build preprocessing view.
-   [ ] Build model selection/configuration.
-   [ ] Build training result import.
-   [ ] Build evaluation view.
-   [ ] Build comparison view.
-   [ ] Build model playground.
-   [ ] Connect API.

### Release

-   [ ] Export adapter.
-   [ ] Test inference endpoint.
-   [ ] Add automated tests.
-   [ ] Review security controls.
-   [ ] Document deployment.
-   [ ] Verify clean setup.
-   [ ] Publish release notes.

## 4. MVP acceptance criteria

The MVP is accepted when: 1. A user can upload a supported CSV and
receive useful validation feedback. 2. A user can inspect the dataset
and class distribution. 3. Preprocessing and data splitting are
reproducible. 4. An experiment stores its dataset version and full
configuration. 5. The training notebook runs in a compatible documented
GPU environment. 6. Training logs and adapter artifacts can be imported.
7. Base and fine-tuned models are evaluated on the same held-out test
set. 8. Metrics and evaluation provenance are visible. 9. The adapter
can be exported and reloaded. 10. The inference API handles valid and
invalid inputs safely. 11. Tests and setup documentation work from a
clean checkout.

## 5. Risks and mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Colab GPU unavailable               Keep the notebook reproducible;
                                      document CPU limitations and
                                      alternate execution options.

  Runtime disconnects                 Save checkpoints and artifacts to
                                      persistent storage during training.

  Package incompatibility             Pin and test a known-compatible
                                      dependency set.

  Dataset is small                    Use stratified splits, monitor
                                      overfitting, and avoid unsupported
                                      generalization claims.

  Label mapping is wrong              Verify dataset feature metadata and
                                      inspect examples before training.

  Data leakage                        Split before any learned
                                      preprocessing; isolate the test
                                      set.

  Model does not improve              Report results honestly and analyze
                                      class-level errors.

  Free hosting changes                Keep deployment configuration
                                      portable and document current
                                      limitations.
  -----------------------------------------------------------------------

## 6. Release checklist

-   [ ] No credentials or tokens committed.
-   [ ] Upload validation and size limits enabled.
-   [ ] API input schemas and bounds enforced.
-   [ ] Resource-intensive endpoints protected.
-   [ ] CORS restricted to intended origins.
-   [ ] Security headers configured.
-   [ ] Authentication/authorization appropriate to deployment.
-   [ ] Dependencies pinned and vulnerability-checked.
-   [ ] Logs do not expose secrets or unnecessary user data.
-   [ ] Model and dataset licenses reviewed.
-   [ ] Evaluation claims backed by saved results.
-   [ ] README setup instructions tested.
-   [ ] Known limitations documented.
