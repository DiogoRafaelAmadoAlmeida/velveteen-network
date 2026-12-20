"""Public-text pipeline learning on tiny models. All mirror I/O is synthetic."""
import json
import sqlite3
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_book_discovery import mirror
from test_model_parallel import Calls
from velveteen import book_discovery, enrollment as en, parallel_learning
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset, prepare_dataset
from velveteen.identity import create_identity
from velveteen.model_parallel import Pipeline
from velveteen.parallel_learning import train
from velveteen.parallel_worker import Worker
from velveteen.tokenizer import ByteBPETokenizer


def prepare(root, name, prefix="a" * 61):
    path = root / name
    raw = root / (name + ".txt")
    raw.write_text("\n\n".join(f"{prefix} {name} example {i}." for i in range(5)))
    prepare_dataset(raw, path, name, "CC0-1.0", validation_fraction=.4)
    return path


@pytest.fixture
def lab(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Keep the sampled training window fixed for exact holdout comparisons.
        monkeypatch.setattr(parallel_learning, "secrets", SimpleNamespace(randbelow=lambda bound: 1))
        identity = tmp_path / "key"
        create_identity(identity)
        root = tmp_path / "pipeline"
        worker = Worker(tmp_path / "store", 1024**2, allow_training=True)
        pipeline = Pipeline(root, identity, worker)
        tok = ByteBPETokenizer.train(["training text"], vocab_size=260)
        pipeline.initialize(ModelConfig(vocab_size=260, d_model=16, n_layers=2,
                                        n_heads=2, context_length=16), tok)
        yield SimpleNamespace(pipe=pipeline, key=identity, data=prepare(tmp_path, "train"),
                              test=prepare(tmp_path, "eval"), cancel=Event(), events=[])
    finally:
        torch.set_num_threads(threads)


def run(lab, **options):
    args = dict(dataset=lab.data, cancel=lab.cancel, report=lab.events.append)
    args.update(options)
    return train(lab.pipe, lab.key, lab.test, **args)


def test_one_window_per_attempt_and_every_validation_token_twice(lab, monkeypatch):
    pipe = lab.pipe
    expected = load_prepared_dataset(lab.test)
    training = load_prepared_dataset(lab.data)
    validation = torch.tensor(pipe.tokenizer.encode_documents(expected.validation_documents))
    stream = torch.tensor(pipe.tokenizer.encode_documents(training.train_documents))
    original = pipe._evaluate
    observed = []

    def evaluate(state, windows):
        pairs = list(windows())
        observed.append(pairs)
        return original(state, lambda: iter(pairs))

    monkeypatch.setattr(pipe, "_evaluate", evaluate)
    step = Mock(wraps=pipe.train_step)
    monkeypatch.setattr(pipe, "train_step", step)
    result = run(lab, steps=2)
    assert result["generation"] == 2 and result["after"] < result["before"]
    assert pipe.last["completed"] == 2 and step.call_count == 2 and len(observed) == 4
    for call in step.call_args_list:
        ids, targets = call.args
        assert torch.equal(ids[0], stream[1:17]) and torch.equal(targets[0], stream[2:18])
        assert call.kwargs["cancel"] is lab.cancel
    for pairs in observed:
        assert len(pairs) > 1
        assert torch.equal(torch.cat([x[0] for x, _ in pairs]), validation[:-1])
        assert torch.equal(torch.cat([y[0] for _, y in pairs]), validation[1:])
    assert [r["completed"] for r in lab.events if r["status"] == "completed"] == [1, 2]
    evidence = pipe._event(pipe.tip)["evidence"]["provenance"]
    assert evidence["evaluation"] == expected.manifest["dataset_id"]
    assert evidence["dataset"] == training.manifest["dataset_id"]
    assert evidence["provenance"]["dataset_license"] == "CC0-1.0"
    assert evidence["start"] == 1
    assert "a" * 61 not in json.dumps(lab.events)


def test_evaluation_pin_survives_restart_and_rollback(lab, tmp_path):
    run(lab)
    lab.pipe.rollback()
    lab.pipe = Pipeline(lab.pipe.root, lab.key, lab.pipe.worker)
    lab.pipe.restore()
    previous = lab.pipe.tip
    lab.test = prepare(tmp_path, "other")
    with pytest.raises(ValueError, match="evaluation pin"):
        run(lab)
    assert lab.pipe.tip == previous


def test_rejection_retains_pin_and_does_not_replace_selected_weights(lab, tmp_path, monkeypatch):
    before = lab.pipe.tip
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[2.5, 2.6]))
    result = run(lab)
    assert result["completed"] == 1 and not result["accepted"] and lab.pipe.tip == before
    lab.test = prepare(tmp_path, "other")
    with pytest.raises(ValueError, match="evaluation pin"):
        run(lab)
    assert lab.pipe.tip == before


def test_no_source_no_consent_or_wrong_identity_cannot_start_discovery(lab, tmp_path, mirror):
    tip = lab.pipe.tip
    with pytest.raises(ValueError, match="exactly one"):
        run(lab, dataset=None)
    with pytest.raises(ValueError, match="exactly one"):
        run(lab, discover_books=True)
    lab.pipe.worker.training = False
    with pytest.raises(ValueError, match="opt in"):
        run(lab, dataset=None, discover_books=True)
    lab.pipe.worker.training = True
    lab.key = tmp_path / "different"
    create_identity(lab.key)
    with pytest.raises(ValueError, match="identity"):
        run(lab, dataset=None, discover_books=True)
    mirror.index.assert_not_called()
    assert lab.pipe.tip == tip and not (lab.pipe.root / "books.sqlite3").exists()


def test_refuse_conversation_sources_overlap_and_tampered_splits(lab, tmp_path):
    tip = lab.pipe.tip
    conversations = tmp_path / "conversation"
    conversations.mkdir()
    (conversations / "manifest.json").write_text('{"dataset_kind":"supervised-conversation"}')
    with pytest.raises(ValueError, match="public plain-text"):
        run(lab, dataset=conversations)
    with pytest.raises(ValueError, match="overlap"):
        run(lab, dataset=lab.test)
    leak = tmp_path / "leaked.txt"
    leak.write_text("\n\n".join(load_prepared_dataset(lab.test).validation_documents))
    prepare_dataset(leak, tmp_path / "leaked", "different source", "CC0-1.0")
    with pytest.raises(ValueError, match="overlap"):
        run(lab, dataset=tmp_path / "leaked")
    (lab.data / "train.txt").write_text("substitution")
    with pytest.raises(ValueError, match="hash mismatch"):
        run(lab)
    assert lab.pipe.tip == tip


@pytest.mark.parametrize("phase", ["before", "after"])
def test_stop_during_evaluation_leaves_no_training_selection(lab, phase):
    old = lab.pipe.tip

    def stop(event):
        if event.get("phase") == phase:
            lab.cancel.set()

    with pytest.raises(InterruptedError):
        run(lab, report=stop)
    assert lab.pipe.tip == old and not lab.pipe.worker.tapes


def test_continuous_training_can_stop_after_one_completed_attempt(lab):
    def stop(event):
        if event["status"] == "completed":
            lab.cancel.set()

    with pytest.raises(InterruptedError):
        run(lab, steps=0, report=stop)
    assert lab.pipe.last["completed"] == 1 and lab.pipe.state["generation"] == 1


def test_only_consenting_participants_receive_activations_on_each_round(lab, tmp_path):
    yes = en.digest("consenting")
    no = en.digest("declined")
    wire = Calls(lab.pipe.owner, {yes: Worker(tmp_path / "yes", 1024**2, allow_training=True),
                                 no: Worker(tmp_path / "no", 1024**2, allow_training=False)})
    lab.pipe.wire = wire

    def revoke(event):
        if event["status"] == "completed" and event["completed"] == 1:
            assert (yes, "backward") in wire.events and (no, "forward") not in wire.events
            wire.remotes[yes].training = False
            wire.events.clear()

    run(lab, steps=2, report=revoke)
    assert (yes, "capacity") in wire.events
    assert not any(op in ("forward", "backward") for _, op in wire.events)
    assert all(holders == [lab.pipe.owner] for holders in lab.pipe.state["placements"])


def test_discovery_history_recovers_after_schedule_loss(lab, mirror, tmp_path, monkeypatch):
    # Force deterministic acceptance for this recovery test. The step still computes real gradients.
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[5., 4.9, 4.9, 4.8]))
    first = run(lab, dataset=None, discover_books=True)
    receipt = first["provenance"]["book"]
    assert receipt["source_id"] == "pg-book-123"
    assert lab.pipe._event(lab.pipe.tip)["evidence"]["provenance"]["book"] == receipt
    # A fresh discovery DB must still skip the edition in the owner's signed history.
    (lab.pipe.root / "books.sqlite3").rename(tmp_path / "withheld.sqlite3")
    second = run(lab, dataset=None, discover_books=True)
    assert second["provenance"]["book"]["source_id"] == "pg-book-124"
    assert [c.args[0] for c in mirror.fetch.call_args_list] == [123, 124]
    assert all(lab.pipe.root in c.args[1].parents for c in mirror.fetch.call_args_list)


def test_cancel_during_discovery_and_invalid_local_receipt(lab, mirror, monkeypatch):
    tip = lab.pipe.tip

    def stop(event):
        if event["status"] == "discovering":
            lab.cancel.set()

    with pytest.raises(InterruptedError):
        run(lab, dataset=None, discover_books=True, report=stop)
    mirror.fetch.assert_not_called()
    lab.cancel.clear()
    acquire = book_discovery.BookDiscovery.acquire

    def tamper(self, *args):
        data, delay = acquire(self, *args)
        with self.db:
            self.db.execute("UPDATE editions SET proof='invalid'")
        return data, delay

    monkeypatch.setattr(book_discovery.BookDiscovery, "acquire", tamper)
    with pytest.raises(ValueError, match="signature"):
        run(lab, dataset=None, discover_books=True)
    assert lab.pipe.tip == tip
    db = sqlite3.connect(lab.pipe.root / "books.sqlite3")
    try:
        assert db.execute("SELECT attempts FROM editions").fetchall() == [(0,)]
    finally:
        db.close()
