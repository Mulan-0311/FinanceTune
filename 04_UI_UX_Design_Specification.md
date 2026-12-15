# FinanceTune --- UI/UX Design Specification

**Version:** 1.0\
**Design direction:** Professional AI/ML engineering workspace

## 1. Product experience

FinanceTune should feel like a focused machine-learning workspace rather
than a generic chatbot or consumer finance app. The interface should
make each stage of the fine-tuning workflow understandable and
traceable.

Primary design principles: - Clarity over decoration. - Strong
information hierarchy. - Visible experiment and dataset provenance. -
Consistent status indicators. - Honest representation of training
state. - Accessible forms, tables, and charts.

## 2. Visual design system

### Color palette

  Token      Hex         Intended use
  ---------- ----------- ---------------------------------
  Navy 950   `#101828`   Sidebar background
  Navy 900   `#172033`   Sidebar surfaces
  Navy 800   `#243149`   Hover/selected sidebar elements
  Blue 600   `#2563EB`   Primary actions and links
  Blue 100   `#DBEAFE`   Subtle informational surfaces
  White      `#FFFFFF`   Main cards and surfaces
  Gray 50    `#F8FAFC`   Main workspace background
  Gray 100   `#F1F5F9`   Secondary surfaces
  Gray 200   `#E2E8F0`   Borders and dividers
  Gray 400   `#94A3B8`   Muted text and icons
  Gray 600   `#475569`   Secondary text
  Gray 800   `#1E293B`   Primary text
  Success    `#16A34A`   Successful states
  Warning    `#D97706`   Warnings
  Error      `#DC2626`   Errors
  Info       `#0284C7`   Informational states

Use semantic colors consistently and do not rely on color alone to
communicate status.

### Typography

-   UI font: Inter.
-   Code, logs, and configuration values: JetBrains Mono.

  Style           Size
  ------------ -------
  Display        32 px
  H1             26 px
  H2             21 px
  H3             17 px
  Body large     16 px
  Body           14 px
  Small          12 px
  Caption        11 px
  Monospace      13 px

Use clear line height and avoid dense paragraphs in dashboard panels.

### Spacing and shape

-   Base spacing unit: 4 px.
-   Spacing scale: 4, 8, 12, 16, 24, 32, 40, 48, 64 px.
-   Buttons and inputs: 8 px radius.
-   Cards: 12 px radius.
-   Modals and large containers: 16 px radius.
-   Status badges: pill shape.
-   Prefer subtle borders over heavy shadows.

## 3. Application shell

### Desktop layout

-   Sidebar width: 248 px.
-   Collapsed sidebar width: 72 px.
-   Header height: 64 px.
-   Main content maximum width: 1440 px.
-   Main workspace background: Gray 50.
-   Sidebar: Navy 950 with clear active navigation state.

### Navigation

Recommended sidebar items: 1. Dashboard 2. Datasets 3. Experiments 4.
Training 5. Evaluation 6. Model Playground 7. Model Export 8. Settings

Show only features that are implemented. Mark future functionality as
unavailable or planned rather than presenting inactive controls as
working.

## 4. Screen inventory

### 4.1 Welcome and setup

Purpose: explain the product and guide first-time setup.

Include: - Product name and concise description. - Setup status. -
Environment and model prerequisites. - Link to documentation. - Primary
action to open the dashboard.

### 4.2 Dashboard

Purpose: summarize project activity and provide entry points.

Include: - Total datasets. - Total experiments. - Latest experiment and
status. - Latest evaluation summary. - Recent activity. - Quick actions:
upload dataset, create experiment, open model playground.

Do not display fabricated metrics or example values as if they were real
user results.

### 4.3 Dataset Manager

Purpose: upload and organize datasets.

Include: - Upload area with accepted formats and size limit. - Dataset
table. - Validation status. - Row count and class count. -
Created/imported date. - Actions to preview and preprocess.

### 4.4 Dataset Preview

Purpose: inspect dataset quality.

Include: - Column mapping. - Table preview. - Missing-value summary. -
Duplicate count. - Label distribution chart. - Validation messages. -
Confirmation before applying preprocessing.

### 4.5 Preprocessing

Purpose: make data preparation explicit.

Include: - Text and label column selectors. - Missing-value handling. -
Duplicate-handling choice. - Label mapping. - Train/validation/test
split controls. - Random seed. - Split summary and validation checks.

### 4.6 Model Selection

Purpose: choose a supported base model.

Include: - Model name and identifier. - Model size. - License
information. - Hardware guidance. - Compatibility status. - Link to
model card.

### 4.7 Training Configuration

Purpose: configure a reproducible experiment.

Include: - Selected dataset version. - Selected base model. - LoRA/QLoRA
mode. - Rank, alpha, dropout, learning rate, epochs. - Batch size,
gradient accumulation, maximum sequence length. - Random seed. -
Validation messages. - Configuration summary. - Export notebook/config
action.

Use sensible defaults but make all training assumptions visible.

### 4.8 Training Monitor

Purpose: inspect training progress or imported results.

Include: - Experiment identifier. - Training state with clear source. -
Loss chart when actual logs are available. - Metric and log table. -
Artifact import status. - Last synchronization/import timestamp.

Important: distinguish `Running` from `Imported`, `Completed`, `Failed`,
`Unknown`, and `Stale`. Do not show a live progress bar for an external
Colab run unless the application has a real status integration.

### 4.9 Evaluation

Purpose: communicate model quality.

Include: - Evaluation dataset and split. - Model version. - Accuracy,
macro precision, macro recall, macro F1. - Per-class metric table. -
Confusion matrix. - Sample predictions and errors. - Evaluation
timestamp and configuration.

### 4.10 Model Comparison

Purpose: compare baseline and fine-tuned model.

Include: - Side-by-side metric cards or table. - Same-test-set
confirmation. - Confusion matrices. - Per-class comparison. - Notes
about prompt and decoding settings. - Clear indication of whether the
fine-tuned model improved, regressed, or showed mixed results.

### 4.11 Model Playground

Purpose: test model predictions.

Include: - Text input. - Submit action. - Predicted sentiment. - Class
scores, only if supported by the model output. - Model/version used. -
Clear disclaimer that output is a classification prediction, not
financial advice.

### 4.12 Model Export

Purpose: help users reuse trained artifacts.

Include: - Adapter name and version. - Artifact files. - Base model
identifier. - Export/download action. - Reload instructions. - Artifact
checksum where available.

### 4.13 Experiment History (later)

Purpose: browse and reproduce past experiments.

Include: - Search and filters. - Dataset/model/configuration metadata. -
Status and timestamps. - Links to metrics and artifacts.

### 4.14 Settings (later)

Purpose: manage user and application preferences.

Include only settings that are implemented, such as theme, storage
location, or account configuration.

## 5. Main user flows

### Flow A --- Dataset preparation

Dashboard → Upload dataset → Validate schema → Preview → Map columns →
Preprocess → Create split → Save dataset version.

### Flow B --- Fine-tuning

Create experiment → Select dataset version → Select base model →
Configure LoRA → Export notebook → Run in Colab → Import logs and
artifacts.

### Flow C --- Evaluation

Open experiment → Select model artifact → Evaluate on held-out test set
→ Review metrics → Compare with baseline.

### Flow D --- Inference and export

Open model playground → Enter financial text → View prediction → Export
adapter → Follow reload/API instructions.

## 6. Reusable components

-   Sidebar navigation.
-   Top application header.
-   Primary, secondary, and destructive buttons.
-   Text inputs, selects, sliders, and file upload.
-   Metric cards.
-   Data tables with pagination.
-   Status badges.
-   Progress indicators.
-   Validation summaries.
-   Confusion matrix.
-   Loss and metric charts.
-   Prediction/result table.
-   Logs viewer.
-   Empty states.
-   Loading skeletons.
-   Error and success notifications.
-   Confirmation dialogs.

Each component should have consistent spacing, labels, keyboard
behavior, and disabled/loading states.

## 7. UI states

Every key screen should define: - **Empty:** explain what is missing and
provide a next action. - **Loading:** show progress without implying
completion. - **Success:** show the result and relevant metadata. -
**Error:** explain the issue and recovery action. - **Offline/stale:**
show the last known data time and clarify that it may be outdated.

For example, if no training logs have been imported, show "No training
results imported yet" rather than an empty chart that looks like zero
loss.

## 8. Responsive behavior

### Desktop

-   Full sidebar.
-   Multi-column dashboard.
-   Tables with full metadata.
-   Side-by-side comparison.

### Tablet

-   Collapsible sidebar.
-   Reduce dashboard columns.
-   Stack configuration and summary panels.

### Mobile

-   Navigation drawer.
-   Single-column layout.
-   Horizontally scrollable tables where necessary.
-   Collapse advanced training settings into expandable sections.
-   Keep primary actions visible and touch targets usable.

## 9. Accessibility requirements

Target WCAG 2.2 AA.

-   Normal text contrast: at least 4.5:1.
-   Large text and meaningful UI graphics: at least 3:1.
-   Full keyboard navigation.
-   Visible focus indicators.
-   Semantic page headings and form labels.
-   Accessible names for icon-only controls.
-   ARIA live regions for status updates where appropriate.
-   Text/table alternatives for charts.
-   Do not communicate status through color alone.
-   Respect reduced-motion preferences.
-   Ensure dialogs manage focus correctly.

## 10. Recommended design order

Design and implement these screens first: 1. Dashboard. 2. Dataset
Manager. 3. Training Configuration. 4. Training Monitor. 5. Evaluation.

These five screens establish the core product workflow. Add the
remaining screens as the corresponding functionality becomes available.
