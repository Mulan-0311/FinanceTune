import pytest

from src.data import loader
from src.services import datasets as dataset_service
from src.utils.config import SAMPLE_DATASET_PATH


def test_sample_dataset_is_valid():
    data = SAMPLE_DATASET_PATH.read_bytes()
    report = dataset_service.inspect_csv(
        data, filename="sample.csv", text_column="sentence", label_column="label"
    )
    assert report["valid"] is True
    assert report["row_count"] == 3453
    assert set(report["labels"]) == {"negative", "neutral", "positive"}
    assert report["labels"]["neutral"] == 2146
    assert report["labels"]["positive"] == 887
    assert report["labels"]["negative"] == 420
    assert report["duplicate_count"] >= 0


def test_upload_rejects_bad_filename(tmp_path):
    with pytest.raises(loader.DatasetError):
        loader.check_filename("data.txt")
    with pytest.raises(loader.DatasetError):
        loader.check_filename("../secret.csv")


def test_upload_rejects_empty_and_oversized():
    with pytest.raises(loader.DatasetError):
        loader.check_size(b"")
    with pytest.raises(loader.DatasetError):
        loader.check_size(b"a" * (loader.MAX_UPLOAD_BYTES + 1))


def test_unsupported_label_is_an_error():
    data = b"sentence,label\nRevenue rose,positive\nRevenue fell,negative\nRevenue flat,sideways\n"
    report = dataset_service.inspect_csv(
        data, text_column="sentence", label_column="label"
    )
    assert report["valid"] is False
    assert any("sideways" in error for error in report["errors"])


def test_missing_column_is_an_error():
    data = b"text,label\nhello,positive\n"
    report = dataset_service.inspect_csv(
        data, text_column="sentence", label_column="label"
    )
    assert report["valid"] is False
    assert any("does not exist" in error for error in report["errors"])


def test_saved_dataset_keeps_checksum_and_original():
    data = SAMPLE_DATASET_PATH.read_bytes()[:20000]
    # Cut at a line boundary so the CSV stays parseable.
    data = data[: data.rfind(b"\n") + 1]
    result = dataset_service.save_dataset(
        name="Upload test",
        data=data,
        filename="upload.csv",
        text_column="sentence",
        label_column="label",
    )
    version = result["version"]
    assert version["checksum"] == loader.checksum_bytes(data)
    assert version["row_count"] > 10
    assert version["split"] is None
    assert version["schema"]["valid"] is True
    stored = dataset_service.get_version(version["id"])
    assert stored["file_path"].endswith("raw.csv")


def test_numeric_labels_show_a_warning():
    data = b"sentence,label\nRevenue rose,2\nRevenue fell,0\nRevenue flat,1\n"
    report = dataset_service.inspect_csv(
        data, text_column="sentence", label_column="label"
    )
    assert any("PhraseBank convention" in warning for warning in report["warnings"])
    report_without_map = dataset_service.inspect_csv(
        data,
        text_column="sentence",
        label_column="label",
        label_map={"2": "positive", "0": "negative", "1": "neutral"},
    )
    assert report_without_map["labels"] == {"negative": 1, "neutral": 1, "positive": 1}
