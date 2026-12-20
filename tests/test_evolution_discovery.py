"""Disposable local histories with synthetic books and a scripted Holochain client."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_evolution import lab
from test_evolution_readers import reader
from velveteen import book_discovery, catalog, enrollment, evolution, evolution_exchange, language_data, peer_transport
from velveteen.checkpoint import load_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, load_prepared_dataset, prepare_dataset
from velveteen.identity import load_identity
from velveteen.model import VelveteenLM


def test_storage_preference_preserves_history_and_never_prunes(lab):
    head = lab.head()
    head.train(3, 1, lab.cancel)
    history = head.read()
    with (head.root / "sparse").open("wb") as file:
        file.truncate(2 * 1024**3)
    assert not head.space_available()
    def reopen(limit):
        return evolution.Evolution(head.root, lab.seed, head.identity, head.dataset, head.evaluation, storage_gib=limit)
    for limit in (4, 8):
        larger = reopen(limit)
        assert larger.space_available() and larger.read() == history
    with pytest.raises(ValueError, match="storage limit"):
        reopen(9)
    assert not lab.head().space_available()
    assert (head.root / "sparse").stat().st_size == 2 * 1024**3


def discovered(lab, *, overlap=False):
    """Model the result of a successful admission. Never contact an external source."""
    cache = lab.root / "discovered"
    cache.mkdir(exist_ok=True)
    raw, prepared = cache / "source.txt", cache / "prepared"
    docs = [f"Story {n}. " + "A ship sails into the harbour. The gulls return to the port. " * 6
            for n in range(1200, 1230)]
    if overlap:
        docs = load_prepared_dataset(lab.root / "holdout").validation_documents
    raw.write_text("\n\n".join(docs))
    manifest = prepare_dataset(raw, prepared, "Synthetic reader", language_data.DISCOVERY_LICENSE)
    del manifest["dataset_id"]
    manifest.update(schema_version=2, dataset_kind="language-pretraining", language="en",
                    source_id="pg-book-1234", source_url=language_data.discovery_url(1234),
                    author="Synthetic author", raw_sha256=manifest.pop("input_sha256"), raw_bytes=raw.stat().st_size)
    manifest["dataset_id"] = enrollment.digest(manifest)
    (prepared / "manifest.json").write_bytes(canonical_json(manifest))
    book = dict(source_id=manifest["source_id"], title=manifest["source"], author=manifest["author"],
                dataset_id=manifest["dataset_id"], sha256=manifest["raw_sha256"], bytes=manifest["raw_bytes"])
    return load_prepared_dataset(prepared), book


def test_discovery_continues_history_and_can_replay_publish_and_rollback_without_cache(lab, monkeypatch):
    head = lab.head()
    head.train(3, 1, lab.cancel)
    previous = head.train(3, 1, lab.cancel, reader=reader(lab, monkeypatch))
    history = head.read()["history"]
    data, book = discovered(lab)
    admit = Mock(return_value=book)
    monkeypatch.setattr(book_discovery, "admission", admit)
    active = head.train(3, 1, lab.cancel, reader=data)
    admit.assert_called_once_with(head.root, data, head.agent)
    assert active["parent_model_id"] == previous["model_id"]
    model = VelveteenLM(ModelConfig.from_dict(active["architecture"]))
    optimizer = torch.optim.AdamW(model.parameters())
    metadata = load_checkpoint(active["run"], model, optimizer, torch.Generator())
    assert metadata["dataset_id"] == book["dataset_id"] and metadata["dataset_manifest_hash"] == data.manifest_hash
    assert metadata["step"] == 9 and all(int(s["step"]) == 9 for s in optimizer.state.values())

    (lab.root / "discovered").rename(lab.root / "evicted")
    (lab.root / "cache").rename(lab.root / "old-cache")
    admit.side_effect = lambda *a: pytest.fail("history must not consult today's admissions")
    head = lab.head()
    replayed = head.read()["history"]
    assert replayed[:-1] == history
    body = replayed[-1]["body"]
    assert body["book"] == book and body["reader"] == book["source_id"]
    assert body["catalog"] == evolution.DISCOVERY_PROTOCOL != catalog.CATALOG_HASH
    assert body["dataset"] == book["dataset_id"]
    profile = peer_transport._peer_profile(identity_path=head.identity, holochain_agent_pubkey="sender")
    client = SimpleNamespace(
        local_agent_pubkey=lambda: "sender",
        list_peer_profiles=lambda: [dict(author="sender", profile=profile, holochain_agent_pubkey="sender")],
        list_datasets=lambda _: [], list_contributions=lambda _: [],
        publish_dataset=Mock(return_value={"action_hash": "dataset"}),
        publish_contribution=Mock(return_value={"action_hash": "contribution"}))
    shared = lab.root / "shared"
    published = evolution_exchange.publish(head, active, shared, client, lab.cancel)
    bundle = peer_transport.PeerBundleStore(shared).get(published["contribution_id"])
    assert {p.name for p in bundle.iterdir()} == {"manifest.json", "update.safetensors"}
    manifest = peer_transport._bundle_manifest(bundle, verify_delta=True)
    assert {k: manifest[k] for k in body["provenance"]} == body["provenance"]
    assert manifest["dataset_source"] == book["title"] and manifest["dataset_id"] == book["dataset_id"]
    assert 0 < len(manifest["dataset_license"].encode()) <= 128
    assert client.publish_dataset.call_args.args[0]["manifest_sha256"] == "sha256:" + data.manifest_hash
    assert head.rollback() == previous
    assert lab.head().read()["history"][:-1] == replayed


def test_discovery_checks_actual_splits_admission_and_holdout_before_training(lab, monkeypatch):
    head = lab.head()
    data, book = discovered(lab)
    monkeypatch.setattr(evolution, "Trainer", lambda **kw: pytest.fail("unverified reader reached training"))
    admit = Mock(return_value=book)
    monkeypatch.setattr(book_discovery, "admission", admit)
    for changed in (dict(source_id="pg-book-55"), dict(source="The Wonderful Wizard of Oz"),
                    dict(author="Baum, L. Frank"), dict(license="unverified"), dict(source_url="changed")):
        manifest = dict(data.manifest, **changed)
        del manifest["dataset_id"]
        manifest["dataset_id"] = enrollment.digest(manifest)
        with pytest.raises(ValueError):
            head.train(1, 1, lab.cancel, reader=replace(data, manifest=manifest))
    admit.assert_not_called()
    for bad in (replace(data, manifest=dict(data.manifest, author="changed")),
                replace(data, train_documents=["substituted", *data.train_documents[1:]]),
                replace(data, validation_documents=data.validation_documents[1:]),
                replace(data, train_conversations=[])):
        with pytest.raises(ValueError):
            head.train(1, 1, lab.cancel, reader=bad)
    for changed in (dict(sha256="0" * 64), dict(bytes=1), dict(dataset_id=head.settings["training"]),
                    dict(title="changed"), dict(source_id="pg-book-55"), dict(author="other")):
        admit.return_value = dict(book, **changed)
        with pytest.raises(ValueError):
            head.train(1, 1, lab.cancel, reader=data)
    overlap, admit.return_value = discovered(lab, overlap=True)
    with pytest.raises(ValueError, match="overlap"):
        head.train(1, 1, lab.cancel, reader=overlap)
    admit.side_effect = ValueError("unapproved acquisition")
    with pytest.raises(ValueError, match="unapproved acquisition"):
        head.train(1, 1, lab.cancel, reader=data)
    assert head.read()["history"] == []


def test_discovery_rejects_bad_scores_and_checks_signed_receipts_on_restart(lab, monkeypatch):
    head = lab.head()
    data, book = discovered(lab)
    monkeypatch.setattr(book_discovery, "admission", lambda *a: book)
    with monkeypatch.context() as m:
        m.setattr(evolution, "_scores", lambda *a: [5.0])
        assert head.train(3, 1, lab.cancel, reader=data) is None
    assert head.read()["history"] == []
    head.train(3, 1, lab.cancel, reader=data)
    raw = json.loads(head.path.read_bytes())
    event = raw["history"][0]
    event["body"]["book"]["sha256"] = "0" * 64
    head.path.write_bytes(canonical_json(raw))
    with pytest.raises(ValueError, match="signature"):
        lab.head()
    # Even a locally signed event cannot switch discovery into a historical catalog.
    event["body"]["catalog"] = catalog.CATALOG_HASH
    event["signature"] = enrollment.sign(load_identity(head.identity), evolution.DOMAIN, event["body"])
    head.path.write_bytes(canonical_json(raw))
    with pytest.raises(ValueError, match="reader provenance"):
        lab.head()
