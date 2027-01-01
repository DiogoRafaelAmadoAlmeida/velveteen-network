"""Reading on disposable, locally signed desktop sessions only."""
from dataclasses import replace
from threading import Event

import pytest
import torch
from torch.nn.functional import cross_entropy

from test_book_discovery import mirror
from test_mixed_study import mixed, rows
from test_parallel_pool import sessions, restart, online
from velveteen import adaptive_reading as ar
from velveteen.book_progress import Cursor
from velveteen.book_queue import BookQueue
from velveteen.model import VelveteenLM
from velveteen.parallel_layers import Stage
from velveteen.parallel_learning import _prepared, _tokens, _holdout, train
from velveteen.parallel_worker import MIB, encode
from velveteen.study_material import unit


def test_actual_long_attention_matches_dense_masked_update_and_old_shard_shapes(sessions, tmp_path):
    a, b, _ = sessions
    p = a.pipe
    cfg = p.config
    data = _prepared(tmp_path / "lesson")
    ids = _tokens(p.tokenizer, data.train_documents, Event())
    w = cfg.context_length
    prefix = ids[:w].unsqueeze(0)
    inputs, labels = ids[w:2*w].unsqueeze(0), ids[w+1:2*w+1].unsqueeze(0)
    dense = VelveteenLM(replace(cfg, context_length=2*w)).eval()
    tensors = {}
    for i, d in enumerate(p.state["digests"]):
        tensors.update(Stage(cfg, i, p.worker.read(p.space, d)).state_dict())
    dense.load_state_dict(tensors)
    predicted = dense(torch.cat((prefix, inputs), 1))[:, w:]
    assert not torch.equal(predicted, dense(inputs))
    loss = cross_entropy(predicted.flatten(0, 1), labels.flatten())
    loss.backward()
    with torch.no_grad():
        for par in dense.parameters():
            par.add_(par.grad, alpha=-.001)
    from velveteen.evolution import _provenance
    provenance = dict(start=w, dataset=data.manifest["dataset_id"], evaluation=p.journal.evaluation,
                      provenance=_provenance(data))
    measured = p.train_step(inputs, labels, prefix=prefix, lr=.001, provenance=provenance,
                            holdout=_holdout(p.validation, w, Event(), lambda _: None, 1))
    assert measured == pytest.approx(float(loss.detach()), abs=1e-6)
    assert p.last["accepted"] and p.last["tokens"] == w
    assert p.config == cfg and p.journal.verify(p.tip)["evidence"]["provenance"] == provenance
    torch.testing.assert_close(p.logits(inputs), dense(inputs), rtol=1e-5, atol=1e-6)
    assert not p.worker.tapes and not p.worker.trials
    with pytest.raises(ValueError):
        p.logits(torch.cat((prefix, inputs), 1))
    online(a, b)
    assert b.pipe.tip == p.tip and torch.equal(p.logits(inputs), b.pipe.logits(inputs))


def test_long_context_falls_back_on_budget_and_distributed_placement(sessions):
    a, b, _ = sessions
    plan = ar.ReadingPlan()
    p = a.pipe
    tokens = torch.arange(80)
    for level in range(1, 5):
        assert plan.state["level"] == level
        for _ in range(ar.BAND):
            plan._adapt(16, 16 * level, .00001, 1.)
    a.worker.budget = 16*MIB
    assert torch.equal(plan.prefix(p, tokens, 60), tokens[12:60].unsqueeze(0))
    assert plan.prefix(p, tokens, 0) is None
    for _ in range(ar.BAND):
        plan._adapt(16, 64, 0., 1.)
    assert plan.state["level"] == 3
    a.worker.budget = a.worker.current_bytes
    assert plan.prefix(p, tokens, 60) is None
    a.worker.budget = 16*MIB
    a.worker.tape_budget = 1
    assert plan.prefix(p, tokens, 60) is None
    a.worker.tape_budget = MIB
    online(a, b)
    assert plan.prefix(p, tokens, 60) is None
    x = encode(torch.zeros(1, 32, p.config.d_model))
    meta = p._meta(1, p.state["digests"][1], step=p.tip, reading_length=32)
    with pytest.raises(ValueError):
        p.serve(b.pipe.owner, "forward", meta, x)
    with pytest.raises(ValueError):
        p.serve(b.pipe.owner, "forward", meta, x, reading_length=32)


def observe(plan, topic, gain, *, position=0, rate=.001, number=0):
    data = unit(topic, number).data
    plan.record(Cursor(number, "", position, 2048, 0, 0), topic, topic, data.manifest["dataset_id"],
                dict(accepted=gain>0, lr=rate, before=5., after=5.-gain), 1., 16, 16)


def test_rewarded_sources_get_priority_then_longest_wait_and_no_subject_without_consent(sessions):
    pipe = sessions[0].pipe
    plan = pipe.health.reading
    for i in range(48):
        observe(plan, "science" if i % 2 else "programming", .0003 if i % 2 else .0001)
    from types import SimpleNamespace
    def choose(mixed=True):
        return plan.choose(SimpleNamespace(holdouts=[]), pipe, mixed, .01, _tokens, Event())
    assert choose(False) is None
    assert choose().topic == "science"
    plan.state["sources"]["science"]["served"] = 48
    plan.state["fresh"] = 112
    assert choose().topic == "programming"
    plan.state["sources"]["programming"]["review"]["dataset"] = "stale"
    assert choose().topic == "science"
    plan.state["sources"]["science"]["review"]["at"] = 110
    assert choose() is None


def test_retry_changes_rate_once_without_stealing_turn_or_repeating_after_restart(sessions, mirror):
    a = sessions[0]
    plan = a.pipe.health.reading
    for _ in range(32):
        observe(plan, "mathematics", 0., rate=1e-5)
    result = mixed(a)
    assert result["practice"]["mode"] == "retry"
    assert result["lr"] == pytest.approx(.0000125)
    assert rows(a.pipe, "SELECT * FROM study_position") == []
    assert not rows(a.pipe, "SELECT * FROM book_coverage")
    assert a.pipe.health.active.attempts == 1
    before = plan.report()
    assert before["fresh"] == 32 and before["modes"]["retry"]["attempts"] == 1
    a.close()
    b = restart(a)
    try:
        assert b.pipe.health.snapshot["reading"] == before
        step = mixed(b)
        assert "practice" not in step and step["study"]["position"] == 16
        assert b.pipe.health.reading.state["fresh"] == 33
        assert "reading" not in b._hello()
    finally:
        b.close()


def test_book_retry_and_review_use_verified_training_windows_and_leave_main_cursor(sessions, mirror):
    a = sessions[0]
    def read(**opts):
        return train(a.pipe, a.identity, a.evaluation, discover_books=True, steps=1,
                     cancel=Event(), report=lambda _: None, **opts)
    result = read(lr=.001)
    plan = a.pipe.health.reading
    key, = plan.state["sources"]
    row = plan.state["sources"][key]
    assert row["name"] == result["title"]
    item = row.get("review") or row["retry"]
    # Recreate two distinct due states to test both kinds on the same book split.
    row["retry"] = item.copy()
    row["review"] = item.copy()
    plan.state["fresh"] = 32
    query = "SELECT * FROM book_coverage"
    cursor = rows(a.pipe, query)
    retry = read()
    assert retry["practice"]["mode"] == "retry" and retry["lr"] == .0005
    assert retry["provenance"] == result["provenance"]
    assert rows(a.pipe, query) == cursor and not rows(a.pipe, "SELECT * FROM book_pending")
    assert "retry" not in row
    plan.state["fresh"] = 48
    review = read()
    assert review["practice"]["mode"] == "review"
    assert review["provenance"] == result["provenance"]
    assert rows(a.pipe, query) == cursor and "review" not in row
    assert read()["reading"]["position"] == 32
    assert mirror.fetch.call_count == 1


def test_evicted_passage_skipped_and_cancelled_practice_does_not_consume_slot(sessions, mirror, monkeypatch):
    a = sessions[0]
    mixed(a, 2)
    plan = a.pipe.health.reading
    row = plan.state["sources"]["123"]
    row["retry"] = row.get("retry") or row["review"]
    plan.state["sources"]["mathematics"].pop("retry", None)
    plan.state["fresh"] = 32
    cancel = Event()
    def stop(event):
        if event.get("practice"):
            cancel.set()
    with pytest.raises(InterruptedError):
        mixed(a, cancel=cancel, report=stop)
    assert plan.state["slot"] == 0 and plan.state["fresh"] == 32
    monkeypatch.setattr(BookQueue, "_from_cache", lambda *args: None)
    assert mixed(a)["study"]["subject"] == "science"
    assert plan.state["fresh"] == 33
    assert mirror.fetch.call_count == 1
