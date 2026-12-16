import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from velveteen.server import LocalRequestHandler


def test_language_report_is_content_addressed_and_records_failed_capability_checks():
    report_path = Path(__file__).parents[1] / "evidence/language-acquisition-v1/experiment.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    claimed_id = report.pop("snapshot_id")
    canonical = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert claimed_id == "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert report["lineage"]["trainable_parameters"] == 5_263_360
    assert report["network_promotion"]["eligible"] is False
    assert report["data"]["pretraining_dataset_id"] != report["data"]["independent_holdout_dataset_id"]
    assert report["training"]["general_language"]["document_coverage_complete"] is False
    assert report["training"]["supervised_conversation"]["document_coverage_complete"] is False
    assert report["stages"]["after_general_language_pretraining"]["multi_turn_sessions"]["exact_matches"] == 0
    assert report["stages"]["after_supervised_conversation_training"]["conversation_cases"]["category_metrics"]["basic_knowledge"]["matches"] == 0


def test_language_report_is_available_to_the_local_dashboard():
    root = Path(__file__).parents[1] / "evidence/language-acquisition-v1"
    handler = LocalRequestHandler.__new__(LocalRequestHandler)
    handler.server = SimpleNamespace(
        language_progress_dir=root,
        curriculum_ledger=None,
        curriculum_participant_id=None,
        network_status_file=root / "missing-network-status.json",
        model_registry=None,
    )
    payload = handler._language_progress_data()
    assert payload["configured"] is True
    assert len(payload["snapshots"]) == 3
    latest = payload["snapshots"][-1]
    assert latest["validation_bits_per_byte"] > 0
    assert latest["training_documents_seen"] == 457
    assert latest["training_documents_available"] == 622
    assert latest["training_document_coverage_complete"] is False
    assert latest["outputs"]
