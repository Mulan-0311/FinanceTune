"""Dataset manager, validation preview and preprocessing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import ui
from src.data import loader
from src.services import datasets as dataset_service
from src.utils.config import (
    DEFAULT_SPLIT,
    LABELS,
    MAX_UPLOAD_BYTES,
    SAMPLE_DATASET_INFO,
    SAMPLE_DATASET_PATH,
)


def render() -> None:
    ui.page_header(
        "Datasets",
        "Upload a labelled CSV, check the schema and class balance, then create a "
        "reproducible stratified split.",
        f"Upload limit: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB · CSV only",
    )

    tab_add, tab_library, tab_prep = st.tabs(
        ["Add dataset", "Library and preview", "Preprocess and split"]
    )

    with tab_add:
        _add_dataset()
    with tab_library:
        _library()
    with tab_prep:
        _preprocess()


def _add_dataset() -> None:
    ui.section_title(
        "Sample dataset",
        "Real data from the Financial PhraseBank 75% agreement subset.",
    )
    st.caption(
        f"{SAMPLE_DATASET_INFO['name']} · {SAMPLE_DATASET_INFO['rows']} rows · "
        f"license {SAMPLE_DATASET_INFO['license']} (non-commercial). Verify the license before reuse."
    )
    if st.button("Load sample dataset", type="primary"):
        try:
            result = dataset_service.create_sample_dataset()
        except dataset_service.DatasetServiceError as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Sample dataset ready: {result['version']['dataset_name']} "
                f"v{result['version']['version']} with {result['version']['row_count']} rows."
            )
            st.session_state["preview_version_id"] = result["version"]["id"]

    st.divider()
    ui.section_title(
        "Upload a CSV", "The file must contain one text column and one label column."
    )

    uploaded = st.file_uploader("CSV file", type=["csv"], key="dataset_upload")
    if not uploaded:
        ui.empty_state(
            "No file selected",
            "Upload a CSV with columns such as sentence and label. "
            "Labels can be positive, negative and neutral.",
        )
        return

    data = uploaded.getvalue()
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("The file is larger than the upload limit.")
        return
    try:
        frame, encoding = loader.read_csv_bytes(data, nrows=5)
    except loader.DatasetError as exc:
        st.error(str(exc))
        return

    columns = list(frame.columns)
    st.caption(f"Detected encoding: {encoding} · {len(columns)} columns")
    col1, col2 = st.columns(2)
    text_column = col1.selectbox("Text column", columns, index=0)
    default_label = next(
        (
            column
            for column in columns
            if column.lower() in ("label", "sentiment", "target")
        ),
        columns[-1],
    )
    label_column = col2.selectbox(
        "Label column", columns, index=columns.index(default_label)
    )

    try:
        probe = dataset_service.inspect_csv(
            data,
            filename=uploaded.name,
            text_column=text_column,
            label_column=label_column,
        )
    except loader.DatasetError as exc:
        st.error(str(exc))
        return

    label_map: dict[str, str] = {}
    unmapped = probe.get("unmapped_labels", {})
    if unmapped:
        st.warning("Some label values are new. Map each value to a sentiment label.")
        suggestion = probe.get("label_mapping_suggestion", {})
        for value in list(unmapped)[:12]:
            default_index = (
                LABELS.index(suggestion.get(value, "neutral"))
                if suggestion.get(value) in LABELS
                else 1
            )
            choice = st.selectbox(
                f"Map label value '{value}' ({unmapped[value]} rows)",
                LABELS,
                index=default_index,
                key=f"map_{value}",
            )
            label_map[value] = choice

    try:
        report = dataset_service.inspect_csv(
            data,
            filename=uploaded.name,
            text_column=text_column,
            label_column=label_column,
            label_map=label_map or None,
        )
    except loader.DatasetError as exc:
        st.error(str(exc))
        return

    _render_report(report)
    name = st.text_input("Dataset name", value=uploaded.name.rsplit(".", 1)[0][:120])
    if report["valid"]:
        if st.button("Save dataset version", type="primary"):
            try:
                result = dataset_service.save_dataset(
                    name=name,
                    data=data,
                    filename=uploaded.name,
                    source="upload",
                    text_column=text_column,
                    label_column=label_column,
                    label_map=label_map or None,
                )
            except (loader.DatasetError, dataset_service.DatasetServiceError) as exc:
                st.error(str(exc))
            else:
                version = result["version"]
                st.success(
                    f"Saved {version['dataset_name']} v{version['version']} with "
                    f"{version['row_count']} rows. Next: Preprocess and split."
                )
                st.session_state["preview_version_id"] = version["id"]
    else:
        st.info("Fix the errors above to save this dataset.")


def _render_report(report: dict) -> None:
    if report["errors"]:
        st.error(
            "Validation errors:\n\n"
            + "\n".join(f"- {item}" for item in report["errors"])
        )
    for warning in report["warnings"]:
        st.warning(warning)
    if report.get("valid"):
        st.success("Schema is valid.")

    counts = {label: report["labels"].get(label, 0) for label in LABELS}
    st.markdown(
        " · ".join(f"**{label}**: {count}" for label, count in counts.items())
        + f" · **rows**: {report['row_count']} · **duplicates**: {report['duplicate_count']}",
        unsafe_allow_html=True,
    )

    if any(counts.values()):
        chart = pd.DataFrame({"rows": list(counts.values())}, index=list(counts))
        st.bar_chart(chart, height=180)

    st.caption("Text and table view of the label distribution:")
    st.dataframe(
        pd.DataFrame({"label": list(counts), "rows": list(counts.values())}),
        hide_index=True,
        use_container_width=True,
    )

    preview = report.get("preview", [])
    if preview:
        table = []
        for row in preview:
            table.append(
                {
                    "row": row.get("_row"),
                    "text": str(row.get("_text", ""))[:160],
                    "label": row.get("_label", ""),
                    "mapped": row.get("_label_mapped", ""),
                }
            )
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)


def _library() -> None:
    datasets = dataset_service.list_datasets()
    if not datasets:
        ui.empty_state("No datasets", "Add a dataset in the first tab.")
        return

    rows = []
    for dataset in datasets:
        latest = dataset.get("latest_version")
        rows.append(
            {
                "dataset": dataset["name"],
                "source": dataset["source"],
                "versions": len(dataset["versions"]),
                "rows (latest)": latest["row_count"] if latest else 0,
                "split": "ready" if latest and latest.get("split") else "not split",
                "created": ui.fmt_time(dataset["created_at"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    all_versions = []
    for dataset in datasets:
        for version in dataset["versions"]:
            all_versions.append((dataset["name"], version))
    labels = {
        f"{name} · v{version['version']} · {version['row_count']} rows": version
        for name, version in all_versions
    }
    choice = st.selectbox("Preview version", list(labels))
    version = labels[choice]

    report = version["schema"]
    ui.metric_cards(
        [
            {
                "label": "Rows",
                "value": version["row_count"],
                "help": f"Dataset version {version['version']}",
            },
            {
                "label": "Split",
                "value": "Ready" if version.get("split") else "Not created",
                "help": ui.fmt_time(version["created_at"]),
            },
            {
                "label": "Checksum",
                "value": (version["checksum"] or "")[:12],
                "help": "SHA-256 prefix",
            },
            {
                "label": "Classes",
                "value": sum(1 for value in report.get("labels", {}).values() if value),
                "help": ", ".join(
                    label for label, count in report.get("labels", {}).items() if count
                ),
            },
        ]
    )
    if report.get("preview"):
        table = pd.DataFrame(
            [
                {
                    "text": str(row.get("_text", ""))[:200],
                    "label": row.get("_label_mapped") or row.get("_label", ""),
                }
                for row in report["preview"]
            ]
        )
        st.dataframe(table, hide_index=True, use_container_width=True)
    try:
        st.dataframe(
            pd.DataFrame(dataset_service.preview_version(version["id"], 20)),
            hide_index=True,
            use_container_width=True,
        )
    except dataset_service.DatasetServiceError as exc:
        st.info(str(exc))

    if version.get("split"):
        split = version["split"]
        st.caption(
            f"Split {split['split_id']} · seed {split['seed']} · "
            f"{'stratified' if split['stratified'] else 'random'} · test checksum "
            f"{split['test_checksum'][:12]}"
        )
    if version.get("preprocessing", {}).get("actions"):
        st.markdown("**Recorded preprocessing actions**")
        for action in version["preprocessing"]["actions"]:
            st.markdown(f"- {action}")


def _preprocess() -> None:
    datasets = dataset_service.list_datasets()
    if not datasets:
        ui.empty_state("No datasets", "Add a dataset in the first tab.")
        return

    mapping = {}
    for dataset in datasets:
        for version in dataset["versions"]:
            mapping[
                f"{dataset['name']} · v{version['version']} ({version['row_count']} rows)"
            ] = version
    choice = st.selectbox("Source version", list(mapping), key="prep_version")
    version = mapping[choice]
    columns = version["schema"].get("columns") or ["text", "label"]

    text_default = 0
    if "sentence" in columns:
        text_default = columns.index("sentence")
    label_default = columns.index("label") if "label" in columns else len(columns) - 1
    col1, col2 = st.columns(2)
    text_column = col1.selectbox(
        "Text column", columns, index=text_default, key="prep_text"
    )
    label_column = col2.selectbox(
        "Label column", columns, index=label_default, key="prep_label"
    )

    st.markdown("**Cleaning**")
    col1, col2 = st.columns(2)
    drop_duplicates = col1.checkbox(
        "Remove exact duplicates (text and label)", value=True
    )
    normalize_whitespace = col2.checkbox(
        "Collapse repeated whitespace",
        value=False,
        help="Word order and meaning do not change.",
    )

    st.markdown("**Split**")
    col1, col2, col3, col4 = st.columns(4)
    train = col1.number_input("Train", 0.1, 0.95, DEFAULT_SPLIT["train"], 0.05)
    validation = col2.number_input(
        "Validation", 0.01, 0.5, DEFAULT_SPLIT["validation"], 0.01
    )
    test = col3.number_input("Test", 0.01, 0.5, DEFAULT_SPLIT["test"], 0.01)
    seed = col4.number_input(
        "Random seed", 0, 2**31 - 1, DEFAULT_SPLIT["seed"], 1, format="%d"
    )
    st.caption(
        "The test split is created once. Do not use it for training, hyperparameter choice or prompt tuning."
    )
    if abs(train + validation + test - 1.0) > 1e-6:
        st.warning("The three proportions must add up to 1.0.")

    if st.button(
        "Create split",
        type="primary",
        disabled=abs(train + validation + test - 1.0) > 1e-6,
    ):
        try:
            new_version = dataset_service.preprocess_version(
                version["id"],
                text_column=text_column,
                label_column=label_column,
                drop_duplicates=drop_duplicates,
                normalize_whitespace=normalize_whitespace,
                train=float(train),
                validation=float(validation),
                test=float(test),
                seed=int(seed),
            )
        except dataset_service.DatasetServiceError as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Created version {new_version['version']} with {new_version['row_count']} rows."
            )
            st.session_state["preview_version_id"] = new_version["id"]
            split = new_version["split"]
            ui.metric_cards(
                [
                    {
                        "label": "Train",
                        "value": split["counts"]["train"],
                        "help": "Used for training",
                    },
                    {
                        "label": "Validation",
                        "value": split["counts"]["validation"],
                        "help": "Used for tuning",
                    },
                    {
                        "label": "Test",
                        "value": split["counts"]["test"],
                        "help": "Held out for final metrics",
                    },
                    {
                        "label": "Test checksum",
                        "value": split["test_checksum"][:10],
                        "help": f"Seed {split['seed']}",
                    },
                ]
            )
            distribution = (
                pd.DataFrame(split["label_distribution"]).fillna(0).astype(int)
            )
            st.caption("Label distribution per split")
            st.dataframe(distribution, use_container_width=True)
            for warning in split.get("warnings", []):
                st.warning(warning)
            for action in new_version["preprocessing"]["actions"]:
                st.markdown(f"- {action}")
            if st.button("Use this version in a new experiment"):
                st.session_state["nav"] = "Experiments"
                st.session_state["experiment_dataset_version"] = new_version["id"]
                st.rerun()
