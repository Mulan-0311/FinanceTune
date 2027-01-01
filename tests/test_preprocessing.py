import pandas as pd
import pytest

from src.data import preprocess


def make_frame(per_class: int = 30) -> pd.DataFrame:
    rows = []
    for label in ("negative", "neutral", "positive"):
        for index in range(per_class):
            rows.append({"text": f"{label} sentence number {index}", "label": label})
    return pd.DataFrame(rows)


def test_split_is_reproducible_and_disjoint():
    frame = make_frame()
    first = preprocess.split_frame(frame, "label", seed=42)
    second = preprocess.split_frame(frame, "label", seed=42)
    assert [len(part) for part in first[:3]] == [len(part) for part in second[:3]]
    train, validation, test = first[0], first[1], first[2]
    assert len(train) + len(validation) + len(test) == len(frame)
    assert set(train["text"]).isdisjoint(set(test["text"]))
    assert set(validation["text"]).isdisjoint(set(test["text"]))
    assert first[3]["stratified"] is True


def test_split_requires_proportions_to_sum_to_one():
    with pytest.raises(ValueError):
        preprocess.split_frame(
            make_frame(), "label", train=0.7, validation=0.1, test=0.1
        )


def test_small_class_falls_back_to_random_split():
    frame = pd.DataFrame(
        {
            "text": [f"sentence {index}" for index in range(40)],
            "label": ["negative", "neutral", "positive"] + ["positive"] * 37,
        }
    )
    train, validation, test, meta = preprocess.split_frame(frame, "label", seed=7)
    assert meta["stratified"] is False
    assert any("not stratified" in warning for warning in meta["warnings"])
    assert len(train) + len(validation) + len(test) == 40


def test_duplicates_and_empty_rows_are_removed():
    frame = pd.DataFrame(
        {
            "text": ["a", "a", "b", "  ", "c"],
            "label": ["positive", "positive", "neutral", "negative", "negative"],
        }
    )
    clean, actions = preprocess.drop_missing_and_duplicates(frame, "text", "label")
    assert len(clean) == 3
    assert any("duplicate" in action for action in actions)
    assert any("empty" in action for action in actions)


def test_ids_are_stable_and_checkums_change_with_data():
    frame = make_frame(5)
    first = preprocess.assign_ids(frame, "te", "salt")
    second = preprocess.assign_ids(frame, "te", "salt")
    assert list(first["id"]) == list(second["id"])
    assert preprocess.split_checksum(first) == preprocess.split_checksum(second)
    changed = first.copy()
    changed.loc[0, "label"] = (
        "positive" if changed.loc[0, "label"] != "positive" else "negative"
    )
    assert preprocess.split_checksum(changed) != preprocess.split_checksum(first)
