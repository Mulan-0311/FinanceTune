


from __future__ import annotations

from sklearn.metrics import (LABELS, """Classification, accuracy_score, and,
                             base, comparison.""", confusion_matrix,
                             fine-tuned, for, from, import, metrics, model,
                             precision_recall_fscore_support, src.utils.config,
                             used)


def compute_metrics(gold: list[str], predicted: list[str], labels: tuple[str, ...] = LABELS) -> dict:
    if len(gold) != len(predicted):
        raise ValueError("The number of gold labels and predictions must match.")
    if not gold:
        raise ValueError("No rows to evaluate.")

    labels = tuple(labels)
    unknown = sorted({label for label in [*gold, *predicted] if label not in labels})
    if unknown:
        raise ValueError(
            "These labels are not part of the task: " + ", ".join(unknown)
        )

    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=list(labels), average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        gold, predicted, labels=list(labels), average="macro", zero_division=0
    )
    matrix = confusion_matrix(gold, predicted, labels=list(labels))

    per_class = {}
    for index, label in enumerate(labels):
        per_class[label] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }

    return {
        "accuracy": round(float(accuracy_score(gold, predicted)), 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "rows": "true label",
            "columns": "predicted label",
            "matrix": matrix.astype(int).tolist(),
        },
        "rows": len(gold),
    }


def compare_metrics(base: dict, tuned: dict) -> dict:
    """Return the metric delta and an honest summary direction."""
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    delta = {key: round(float(tuned[key]) - float(base[key]), 4) for key in keys}
    changes = [delta[key] for key in keys]
    if all(value > 0 for value in changes):
        direction = "improved"
    elif all(value < 0 for value in changes):
        direction = "regressed"
    elif all(abs(value) < 1e-9 for value in changes):
        direction = "no_change"
    else:
        direction = "mixed"
    return {
        "delta": delta,
        "direction": direction,
        "base_rows": base.get("rows"),
        "tuned_rows": tuned.get("rows"),
        "same_row_count": base.get("rows") == tuned.get("rows"),
    }


def confusion_rows(matrix: dict) -> list[dict]:
    labels = matrix["labels"]
    rows = []
    for index, label in enumerate(labels):
        item = {"true_label": label}
        for column, predicted in enumerate(labels):
            item[predicted] = int(matrix["matrix"][index][column])
        rows.append(item)
    return rows
