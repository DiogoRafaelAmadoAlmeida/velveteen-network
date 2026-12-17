"""Use disposable histories, synthetic reader pins and an in-memory conductor."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_evolution import lab
from velveteen import catalog, enrollment, evolution, evolution_exchange, peer_transport
from velveteen.checkpoint import load_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, load_prepared_dataset, prepare_dataset
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer


def reader(lab, monkeypatch, key="pg-alice-11", *, overlap=False):
    """Pin a local fixture as if it had passed the catalog's preparation step."""
    cache = lab.root / "cache"
    target = cache / ("alice" if key == "pg-alice-11" else key)
    resource = catalog.RESOURCES[key]
    source = lab.root / f"{key}.txt"
    count = 24 if key == "pg-alice-11" else 38
    paragraphs = [f"Story {n}. " + "A ship sails into the harbour. The gulls return to the port. " * 6
                  for n in range(900, 900 + count)]
    if overlap:
        paragraphs = load_prepared_dataset(lab.root / "holdout").validation_documents
    source.write_text("\n\n".join(paragraphs))
    manifest = prepare_dataset(source, target, resource["title"], resource["license"])
    del manifest["dataset_id"]
    manifest.update(source_id=key, dataset_kind="language-pretraining")
    manifest["dataset_id"] = enrollment.digest(manifest)
    (target / "manifest.json").write_bytes(canonical_json(manifest))
    monkeypatch.setitem(catalog.SPLITS, key, manifest["dataset_id"])
    monkeypatch.setattr(catalog, "download_source", lambda *a, **k: pytest.fail("unexpected download"))
    return catalog.acquire_reader(cache, key, 524288, lab.cancel, 0)


def test_rotation_preserves_signed_sample_history_optimizer_sampler_and_totals(lab, monkeypatch):
    head = lab.head()
    active = head.train(3, 1, lab.cancel)
    original = head.read()["history"][0]
    assert "reader" not in original["body"]
    first = reader(lab, monkeypatch)
    second = reader(lab, monkeypatch, "pg-reader-14668")
    model = VelveteenLM(ModelConfig.from_dict(active["architecture"]))
    tokenizer = ByteBPETokenizer.load(lab.seed / "tokenizer.json")
    expected = torch.Generator()
    load_checkpoint(active["run"], model, generator=expected)
    for step, book in ((6, first), (9, second), (12, first)):
        head = lab.head()
        previous = active
        active = head.train(3, 1, lab.cancel, reader=book)
        assert active["parent_model_id"] == previous["model_id"]
        run = Path(active["run"])
        optimizer, generator = torch.optim.AdamW(model.parameters()), torch.Generator()
        metadata = load_checkpoint(run, model, optimizer, generator)
        assert metadata["dataset_id"] == book.manifest["dataset_id"]
        assert metadata["dataset_manifest_hash"] == book.manifest_hash
        assert json.loads((run / "dataset_manifest.json").read_text()) == book.manifest
        assert metadata["step"] == step and metadata["metrics"]["tokens_processed_total"] == step * 64
        assert all(int(s["step"]) == step for s in optimizer.state.values())
        assert metadata["metrics"]["training_documents_available"] == len(book.train_documents)
        limit = len(tokenizer.encode_documents(book.train_documents)) - model.config.context_length
        for _ in range(3):
            torch.randint(0, limit, (4,), generator=expected)
        assert torch.equal(generator.get_state(), expected.get_state())
        state = head.read()
        assert state["history"][0] == original
        body = state["history"][-1]["body"]
        assert body["dataset"] == book.manifest["dataset_id"] and body["reader"] == book.manifest["source_id"]
        assert body["catalog"] == catalog.CATALOG_HASH and body["steps"] == 3 and body["tokens"] == 192
    (lab.root / "cache").rename(lab.root / "evicted")
    assert lab.head().rollback() == previous
    assert lab.head().train(3, 1, lab.cancel)["parent_model_id"] == previous["model_id"]


@pytest.mark.parametrize("key", catalog.SPLITS)
def test_signed_reader_publication_after_cache_eviction_uses_verified_transfer_schema(lab, monkeypatch, key):
    head = lab.head()
    head.train(3, 1, lab.cancel)
    book = reader(lab, monkeypatch, key)
    active = head.train(5, 1, lab.cancel, reader=book)
    (lab.root / "cache").rename(lab.root / "evicted")
    head = lab.head()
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
    manifest = peer_transport._bundle_manifest(bundle, verify_delta=True)
    expected = dict(dataset_id=book.manifest["dataset_id"], dataset_manifest_hash=book.manifest_hash,
                    dataset_source=book.manifest["source"], dataset_license=book.manifest["license"],
                    sample_count=len(book.train_documents), validation_sample_count=len(book.validation_documents))
    assert head.read()["history"][-1]["body"]["provenance"] == expected
    if key == "pg-alice-11":
        expected["dataset_license"] = (
            "Public-domain text after removal of Project Gutenberg header and trademark material. "
            "Verify local jurisdiction before reuse.")
    assert 0 < len(manifest["dataset_license"].encode()) <= 128  # Original transfer hApp limit.
    assert {k: manifest[k] for k in expected} == expected
    assert manifest["parent_checkpoint_id"] == evolution.address(head.seed)
    assert manifest["local_checkpoint_id"] == active["checkpoint_id"]
    assert manifest["local_steps"] == 5 and manifest["training_tokens"] == 320
    assert {p.name for p in bundle.iterdir()} == {"manifest.json", "update.safetensors"}
    client.publish_dataset.assert_called_once_with(dict(
        schema_version=1, dataset_id=book.manifest["dataset_id"], manifest_sha256="sha256:" + book.manifest_hash,
        license=expected["dataset_license"], source_uri=book.manifest["source"],
        training_examples=len(book.train_documents), validation_examples=len(book.validation_documents)))
    entry, action = client.publish_contribution.call_args.args
    assert action == "dataset" and entry["dataset_id"] == book.manifest["dataset_id"]
    assert entry["training_tokens"] == 320 and entry["training_steps"] == 5
    raw = json.loads(head.path.read_bytes())
    raw["history"][-1]["body"]["provenance"]["dataset_license"] = "changed"
    head.path.write_bytes(canonical_json(raw))
    with pytest.raises(ValueError, match="signature"):
        lab.head()


def test_unapproved_or_modified_reader_cannot_advance_or_reach_optimizer(lab, monkeypatch):
    head = lab.head()
    book = reader(lab, monkeypatch)
    monkeypatch.setattr(evolution, "Trainer", lambda **kw: pytest.fail("unverified reader reached training"))
    for bad in ("pg-alice-11", load_prepared_dataset(head.dataset),
                replace(book, manifest=dict(book.manifest, source_id="pg-wizard-55")),
                replace(book, manifest=dict(book.manifest, license="changed")),
                replace(book, train_documents=["substituted", *book.train_documents[1:]]),
                replace(book, validation_documents=book.validation_documents[:-1]),
                replace(book, train_conversations=[]), replace(book, validation_conversations=[])):
        with pytest.raises(ValueError):
            head.train(1, 1, lab.cancel, reader=bad)
    overlap = reader(lab, monkeypatch, overlap=True)
    with pytest.raises(ValueError, match="overlap"):
        head.train(1, 1, lab.cancel, reader=overlap)
    assert head.read()["history"] == []


def test_rejected_reader_cannot_be_published_and_stop_prevents_training(lab, monkeypatch):
    head = lab.head()
    book = reader(lab, monkeypatch)
    monkeypatch.setattr(evolution, "_scores", lambda *a: [5.0])
    assert head.train(2, 1, lab.cancel, reader=book) is None
    with pytest.raises(ValueError, match="locally trained"):
        evolution_exchange.publish(head, head.read()["active"], lab.root / "shared", None, lab.cancel)
    lab.cancel.set()
    with pytest.raises(InterruptedError):
        head.train(2, 1, lab.cancel, reader=book)
    assert head.read()["history"] == []
