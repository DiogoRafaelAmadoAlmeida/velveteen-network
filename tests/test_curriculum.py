import hashlib
import json

import pytest

from velveteen.curriculum import assign_dataset_shard, complete_dataset_shard, curriculum_status, record_stage_evaluation
from velveteen.dataset import load_prepared_dataset, prepare_dataset


def test_deterministic_text_shards_are_complementary_and_persistent(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("\n\n".join(f"Document {index} contains language examples." for index in range(20)), encoding="utf-8")
    dataset_dir = tmp_path / "prepared"
    manifest = prepare_dataset(source, dataset_dir, "local test", "MIT", validation_fraction=0.2)
    count = 4
    participants = [f"participant-{index}" for index in range(count)]
    train_sets = []
    shard_ids = []
    for index, participant in enumerate(participants):
        result = assign_dataset_shard(
            dataset_dir, tmp_path / f"shard-{index}", ledger_path=tmp_path / f"ledger-{index}.json",
            participant_id=participant, participant_roster=participants, shard_count=count,
        )
        assert result["shard_index"] == index
        prepared = load_prepared_dataset(tmp_path / f"shard-{index}")
        train_sets.append(set(prepared.train_documents))
        shard_ids.append(result["shard_id"])
        assert prepared.validation_documents == load_prepared_dataset(dataset_dir).validation_documents
    assert all(train_sets[left].isdisjoint(train_sets[right]) for left in range(count) for right in range(left + 1, count))

    ledger = tmp_path / "ledger-0.json"
    resumed = assign_dataset_shard(dataset_dir, tmp_path / "shard-0-recovered", ledger_path=ledger,
                                    participant_id=participants[0], participant_roster=list(reversed(participants)), shard_count=count)
    assert resumed["shard_id"] == shard_ids[0]
    assert resumed["status"] == "resumed"
    state = complete_dataset_shard(ledger, participants[0], shard_ids[0], training_tokens=128, documents_processed=4)
    assert state["total_training_tokens"] == 128
    assert state["training_documents_processed"] == 4
    assert state["document_coverage_complete"] is False
    assert state["assignments"][0]["status"] == "complete"
    assert json.loads(ledger.read_text())["participant_id_hash"] == hashlib.sha256(participants[0].encode()).hexdigest()
    with pytest.raises(ValueError, match="already completed"):
        assign_dataset_shard(dataset_dir, tmp_path / "next-shard", ledger_path=ledger,
                             participant_id=participants[0], participant_roster=participants)


def test_roster_enforces_unique_complementary_assignment(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("\n\n".join(f"Document {index} contains language examples." for index in range(30)), encoding="utf-8")
    dataset_dir = tmp_path / "prepared"
    prepare_dataset(source, dataset_dir, "local test", "MIT", validation_fraction=0.2)
    roster = ["peer-c", "peer-a", "peer-b"]
    assigned = []
    for participant in roster:
        result = assign_dataset_shard(
            dataset_dir, tmp_path / f"{participant}-shard", ledger_path=tmp_path / f"{participant}.json",
            participant_id=participant, participant_roster=roster,
        )
        assigned.append(result["shard_index"])
    assert sorted(assigned) == [0, 1, 2]
    with pytest.raises(ValueError, match="must appear"):
        assign_dataset_shard(dataset_dir, tmp_path / "unknown", ledger_path=tmp_path / "unknown.json",
                             participant_id="peer-d", participant_roster=roster)
    with pytest.raises(ValueError, match="must equal"):
        assign_dataset_shard(dataset_dir, tmp_path / "wrong-count", ledger_path=tmp_path / "other.json",
                             participant_id="peer-a", participant_roster=roster, shard_count=4)


def test_curriculum_gates_on_scores_and_rejects_retention_regressions(tmp_path):
    ledger = tmp_path / "ledger.json"
    participant = "stable-node-id"
    first = record_stage_evaluation(ledger, participant, "language_foundations", {
        "vocabulary_accuracy": 0.9,
        "punctuation_accuracy": 0.85,
    })
    assert first["current_stage"]["id"] == "grammar"
    second = record_stage_evaluation(ledger, participant, "grammar", {
        "grammar_accuracy": 0.9,
        "sentence_construction_accuracy": 0.85,
        "vocabulary_accuracy": 0.7,
    })
    assert second["current_stage"]["id"] == "grammar"
    assert second["stage_evaluations"]["grammar"]["passed"] is False
    assert "vocabulary_accuracy" in second["stage_evaluations"]["grammar"]["regressions"]

    below_threshold = record_stage_evaluation(ledger, participant, "grammar", {
        "grammar_accuracy": 0.79,
        "sentence_construction_accuracy": 0.9,
        "vocabulary_accuracy": 0.88,
        "punctuation_accuracy": 0.84,
    })
    assert below_threshold["current_stage"]["id"] == "grammar"
    assert below_threshold["stage_evaluations"]["grammar"]["below_threshold"] == ["grammar_accuracy"]
