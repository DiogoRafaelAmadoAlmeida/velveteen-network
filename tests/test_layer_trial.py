"""Automatic desktop depth comparisons on disposable signed models only."""
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from test_book_discovery import mirror
from test_parallel_pool import sessions, restart, online
from test_shared_retention import files
from velveteen import layer_trial as trial, learning_health as health
from velveteen.parallel_learning import _prepared, _tokens, train
from velveteen.parallel_worker import MIB, content


def plateau(pool):
    pool.worker.budget = 16 * MIB
    observer = pool.pipe.health
    observer.active = health.Period()
    observer.completed = [health.Period(health.WINDOW, 0, 0., 1.)] * health.PATIENCE
    observer._save(pool.pipe)
    assert observer.due(pool.pipe)


def run(pool, cancel=None, rate=.001):
    ids = torch.arange(16 * trial.STEPS + 1, dtype=torch.long) % 80
    trial.try_layer(pool.pipe, ids, 0, rate, None, [], cancel or Event())
    pool._snapshot()
    return pool.status()["learning_health"]["trial"]


def verdict(**changes):
    fields = dict(loss=3.98, accepted=3, seconds=4., scores={"prose": 5.})
    a = SimpleNamespace(**fields)
    b = SimpleNamespace(**(fields | {"loss": 3.96} | changes))
    return trial._decision(a, b, 4., {"prose": 5.}, 3., 2.98, 2.95)


def test_gain_speed_transfer_and_current_retention_are_independent_requirements():
    assert verdict() == "passed"
    assert verdict(loss=3.979) == "gain"
    assert verdict(accepted=1) == "gain"
    assert verdict(seconds=8.) == "speed"
    assert verdict(scores={"prose": 5.000001}) == "retention"
    with pytest.raises(ValueError):
        verdict(seconds=float("nan"))
    a = SimpleNamespace(loss=3.98, seconds=4.)
    b = SimpleNamespace(loss=3.96, seconds=4., scores={"prose": 5.}, accepted=3)
    assert trial._decision(a, b, 4., {"prose": 5.}, 3., 2.98, 2.99) == "transfer"


def test_control_reproduces_ordinary_training_weights_and_loss(sessions, tmp_path):
    pool = sessions[0]
    pipe = pool.pipe
    raw = tuple(pipe.worker.read(pipe.space, digest) for digest in pipe.state["digests"])
    lesson = _prepared(tmp_path / "lesson")
    stop = Event()
    window = _tokens(pipe.tokenizer, lesson.train_documents, stop)[:pipe.config.context_length + 1]
    proposed = trial._Copy(pipe.config, raw).proposal(window, .001, stop)
    assert pool.train_once(tmp_path / "lesson", lr=.001, start=0)["accepted"]
    assert proposed.state["digests"] == pipe.state["digests"]
    assert proposed.score(pipe.validation, stop) == pipe.state["loss"]


def test_real_plateau_comparison_does_not_consume_or_publish_experiments(sessions, tmp_path):
    pool = sessions[0]
    assert pool.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    pipe = pool.pipe
    old, weights = pipe.tip, files(pool)
    records = {p.name: p.read_bytes() for p in (pipe.root / "records").glob("*.json")}
    assert run(pool) is None
    plateau(pool)
    summary = run(pool, rate=1e-80)
    assert summary["status"] == "gain" and summary["attempts"] == trial.STEPS
    assert summary["control_gain"] == summary["larger_gain"] == 0.
    assert summary["remaining"] == 3000
    assert pipe.tip == old and files(pool) == weights and not pool.worker.trials
    assert {p.name: p.read_bytes() for p in (pipe.root / "records").glob("*.json")} == records
    assert not (pipe.root / "study-baseline.json").exists()
    assert "trial" not in pool._hello()
    pool.close()
    again = restart(pool)
    try:
        assert again.pipe.health.trial == summary and not again.pipe.health.due(again.pipe)
        again.train_once(tmp_path / "lesson", lr=1e-80)
        assert again.pipe.health.trial["remaining"] == 2999
    finally:
        again.close()


def test_passing_comparison_appends_only_identity_and_preserves_chat_restart_cleanup_and_peer(sessions, tmp_path, monkeypatch):
    pool, peer, _ = sessions
    pipe = pool.pipe
    assert pool.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    plateau(pool)
    old = pipe.tip
    previous = pipe.journal.read(old)
    seed = pipe._seed_digests
    prompt = torch.tensor([[2, 4, 6, 8]])
    before = pipe.logits(prompt)
    # Force only the terminal decision. The real training, scoring, identity
    # equivalence and publication paths must all run.
    monkeypatch.setattr(trial, "_decision", lambda *args: "passed")
    report = run(pool)
    assert report["status"] == "added"
    head = pipe.journal.verify(pipe.tip)
    assert head["previous"] == old and head["action"] == "grow"
    assert head["generation"] == previous["generation"] and head["loss"] == previous["loss"]
    assert head["digests"][:-1] == previous["digests"]
    assert head["digests"][-1] == content(pipe._new_block(pipe.config, pipe.config.n_layers, int(old[7:23], 16)))
    assert torch.equal(before, pipe.logits(prompt))
    assert not pipe.health.completed and not pipe.health.due(pipe)
    assert set(files(pool)) == seed | set(head["digests"])
    pool.close()
    again = restart(pool)
    try:
        assert again.pipe.health.trial == report and torch.equal(before, again.pipe.logits(prompt))
        assert again.train_once(tmp_path / "lesson", lr=.001)["accepted"]
        assert set(files(again)) == seed | set(again.pipe.state["digests"])
        online(again, peer)
        assert peer.pipe.tip == again.pipe.tip and peer.pipe.config == again.pipe.config
        assert torch.equal(peer.pipe.logits(prompt), again.pipe.logits(prompt))
    finally:
        again.close()


@pytest.mark.parametrize("reason", ["disk", "ram", "cancel", "changed", "error", "recovered"])
def test_capacity_stop_and_stale_trials_keep_the_selected_model(sessions, monkeypatch, reason, tmp_path):
    pool = sessions[0]
    pipe = pool.pipe
    plateau(pool)
    before = pipe.tip
    stop = Event()
    def compare(*args):
        if reason == "cancel":
            stop.set()
        elif reason == "changed":
            assert pool.train_once(tmp_path / "lesson", lr=.001)["accepted"]
        elif reason == "error":
            raise ValueError("unscorable")
        else:
            pytest.fail("ineligible or recovered reader ran a trial")
        return "passed", {}
    monkeypatch.setattr(trial, "_compare", compare)
    if reason == "disk":
        pool.worker.disk_budget = pool.worker.used + 1
    elif reason == "ram":
        pool.worker.budget = pool.worker.current_bytes
    elif reason == "recovered":
        pipe.health.active = health.Period(1, 1, health.MIN_GAIN, 1.)
    if reason == "cancel":
        with pytest.raises(InterruptedError):
            run(pool, stop)
        assert pipe.health.trial["status"] == "interrupted"
    else:
        run(pool, stop)
    assert pipe.config == pipe.base and (pipe.tip != before) == (reason == "changed")
    if reason in ("disk", "ram"):
        assert pipe.health.trial["status"] == "deferred"
    if reason == "error":
        assert pipe.health.trial["status"] == "unavailable"


def test_automatic_schedule_runs_before_book_cursor_and_never_touches_subject_order(sessions, mirror):
    pool = sessions[0]
    plateau(pool)
    def read():
        return train(pool.pipe, pool.identity, pool.evaluation, discover_books=True, mixed_curriculum=True,
                     steps=1, cancel=Event(), report=lambda _: None, lr=1e-80)
    subject = read()
    assert subject["study"]["attempts"] == 1
    assert pool.pipe.health.trial["status"] == "gain"
    assert pool.pipe.health.active.attempts == 1
    book = read()
    assert book["reading"]["position"] == 16 and book["reading"]["attempted"] == 1
    assert pool.pipe.health.active.attempts == 2
    assert pool.pipe.health.trial["remaining"] == 2998
