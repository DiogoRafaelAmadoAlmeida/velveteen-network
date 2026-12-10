import pytest

from velveteen.dataset import load_prepared_dataset, prepare_dataset


def test_dataset_manifest_is_reproducible_and_detects_tampering(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("first paragraph\n\nsecond paragraph\n\nsecond paragraph\n", encoding="utf-8")
    first = prepare_dataset(source, tmp_path / "prepared", "local test", "CC0-1.0", seed=4)
    assert first["duplicates_removed"] == 1
    dataset = load_prepared_dataset(tmp_path / "prepared")
    assert len(dataset.train_documents) == 1
    assert len(dataset.validation_documents) == 1

    (tmp_path / "prepared" / "train.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="split hash"):
        load_prepared_dataset(tmp_path / "prepared")


def test_dataset_requires_provenance_and_enough_paragraphs(tmp_path):
    source = tmp_path / "one.txt"
    source.write_text("only one paragraph", encoding="utf-8")
    with pytest.raises(ValueError, match="source and license"):
        prepare_dataset(source, tmp_path / "out", "", "CC0")
    with pytest.raises(ValueError, match="at least two"):
        prepare_dataset(source, tmp_path / "out", "test", "CC0")


def test_dataset_size_can_be_capped_deterministically(tmp_path):
    source = tmp_path / "many.txt"
    source.write_text("one\n\ntwo\n\nthree\n\nfour\n", encoding="utf-8")
    manifest = prepare_dataset(source, tmp_path / "limited", "fixture", "CC0-1.0", max_documents=2)
    assert manifest["cleaned_unique_documents"] == 4
    assert manifest["selected_documents"] == 2
    dataset = load_prepared_dataset(tmp_path / "limited")
    assert len(dataset.train_documents) + len(dataset.validation_documents) == 2
