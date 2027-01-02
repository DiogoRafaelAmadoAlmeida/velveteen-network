"""Isolated API and assignment tests. Native Holochain is covered by the private drill."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json

import pytest
import torch

from test_book_discovery import mirror
from velveteen import parallel_pool
from velveteen.book_progress import ReadingProgress
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import prepare_dataset
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.parallel_pool import Pool
from velveteen.parallel_worker import Worker, MIB
from velveteen.server import ParallelHandler, ThreadingHTTPServer
from velveteen.tokenizer import ByteBPETokenizer


class Calls:
    def __init__(self, agent, instances):
        self.agent_id, self.instances = agent, instances
        self.calls = []

    def refresh(self):
        return dict(self.instances)

    def call(self, agent_id, op, meta, data=b"", *, timeout=None):
        self.calls.append((op, meta, data))
        return self.instances[agent_id].handle(self.agent_id, op, meta, data)


@pytest.fixture
def sessions(tmp_path):
    torch.manual_seed(111)
    tok = ByteBPETokenizer.train(["The apple is red. " * 20], vocab_size=280)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=3, n_heads=4, context_length=16)
    model = VelveteenLM(cfg)
    seed = tmp_path / "source"
    tok.save(seed / "tokenizer.json")
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, cfg, {},
                    tok.tokenizer_id, "training", "data", {})
    for name in ("test", "lesson", "other"):
        path = tmp_path / (name + ".txt")
        path.write_text(f"The red apples in our small garden grow in the rain. {name} fruit.\n\n"
                        f"The red apples in our small garden grow in the sun. {name} trees.")
        prepare_dataset(path, tmp_path / name, name, "CC0-1.0")
    instances = {}
    pools = []
    for n in range(3):
        root = tmp_path / str(n)
        key = root / "identity"
        identity = create_identity(key)["agent_id"]
        w = Worker(root / "shards", MIB, allow_training=True)
        pool = Pool(root, key, w, seed, tmp_path / "test")
        pool.connect(Calls(identity, instances))
        pools.append(pool)
    yield pools
    for p in pools:
        p.close()


def online(*pools):
    network = pools[0].wire.instances
    network.clear()
    network.update({p.pipe.owner: p for p in pools})
    for _ in range(2):
        for p in pools:
            p.refresh(network)


def restart(p):
    worker = Worker(p.worker.root, p.worker.budget, allow_training=True)
    again = Pool(p.root.parent, p.identity, worker, p.seed, p.evaluation)
    again.connect(Calls(p.pipe.owner, p.wire.instances))
    return again


CHAT = {"prompt": "One public apple", "max_new_tokens": 2}


def test_offline_profile_does_not_delay_each_newcomer_probe(sessions, monkeypatch):
    a, b, newcomer = sessions
    clock = [1000.]
    monkeypatch.setattr(parallel_pool.time, "monotonic", lambda: clock[0])
    a.wire.instances.update({p.pipe.owner: p for p in sessions})
    send = a.wire.call
    attempts = []

    def call(agent, op, *args, **kwargs):
        attempts.append(agent)
        if agent == b.pipe.owner:
            raise TimeoutError
        return send(agent, op, *args, **kwargs)

    monkeypatch.setattr(a.wire, "call", call)
    a._probe(a.wire.refresh())
    a._probe(a.wire.refresh())
    assert attempts.count(b.pipe.owner) == 1
    assert attempts.count(newcomer.pipe.owner) == 2
    assert set(a.members()) == {newcomer.pipe.owner}
    clock[0] += 31
    a._probe(a.wire.refresh())
    assert attempts.count(b.pipe.owner) == 2
    # The returning computer can establish contact without waiting for a retry.
    b._probe(a.wire.refresh())
    monkeypatch.setattr(a.wire, "call", send)
    a._probe(a.wire.refresh())
    assert set(a.members()) == {b.pipe.owner, newcomer.pipe.owner}
    assert not a._probe_retry


def test_incoming_status_survives_simultaneous_outbound_timeout(sessions, monkeypatch):
    a, b, _ = sessions
    a.wire.instances.update({p.pipe.owner: p for p in (a, b)})

    def timeout(*args, **kwargs):
        b._probe(b.wire.refresh())
        raise TimeoutError

    monkeypatch.setattr(a.wire, "call", timeout)
    a._probe(a.wire.refresh())
    assert set(a.members()) == {b.pipe.owner}
    assert not a._probe_retry


def test_one_lost_reply_keeps_both_counts_until_real_expiry(sessions, monkeypatch):
    a, b, _ = sessions
    clock = [1000.]
    monkeypatch.setattr(parallel_pool.time, "monotonic", lambda: clock[0])
    a.wire.instances.update({p.pipe.owner: p for p in (a, b)})
    a._probe(a.wire.refresh())
    deadline = a.online[b.pipe.owner][0]
    send = a.wire.call

    def lost_reply(agent, op, *args, **kwargs):
        assert op == "shared/status" and kwargs["timeout"] > 4
        send(agent, op, *args, **kwargs)
        clock[0] += kwargs["timeout"]
        raise TimeoutError

    monkeypatch.setattr(a.wire, "call", lost_reply)
    a._probe(a.wire.refresh())
    assert a.status()["peers"] == b.status()["peers"] == 2
    assert a.online[b.pipe.owner][0] == deadline and not a._probe_retry
    clock[0] = deadline + 1
    assert a.status()["peers"] == b.status()["peers"] == 1
    with pytest.raises(ValueError, match="membership"):
        a.handle(b.pipe.owner, "shared/capacity", b._hello())


def test_catchup_holds_the_parent_then_uses_each_remote_tensor_once(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    for pool, rate in ((b, .001), (a, .01)):
        online(pool)
        assert pool.train_once(tmp_path / "lesson", lr=rate)["accepted"]
    assert a.train_once(tmp_path / "lesson")["accepted"]
    selected, previous = a.pipe.tip, b.pipe.tip
    old_files = [b.worker._path(b.pipe.space, d) for d in b.pipe.state["digests"]]
    select = b.pipe._select

    def checked_select(*args):
        assert all(f.is_file() for f in old_files)
        return select(*args)
    a.wire.instances[b.pipe.owner] = b
    a.wire.calls.clear()
    a.refresh(a.wire.refresh())
    assert a.pipe.tip == selected and a.status()["peers"] == 2 and not a.status()["synced"]
    assert "same model" in a.warning
    assert not any(op in ("shared/put", "shared/backup") for op, _, _ in a.wire.calls)
    b.wire.calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(b.pipe, "_select", checked_select)
        b.refresh(b.wire.refresh())
    reads = [m["digest"] for op, m, _ in b.wire.calls if op == "shared/read"]
    expected = list(a.pipe.state["digests"])
    # Growth can assign the new block to A. B reads that extra disk backup.
    if b.pipe.state["placements"][-1] == [a.pipe.owner]:
        expected.append(b.pipe.state["digests"][-1])
    assert sorted(reads) == sorted(expected)
    assert b.pipe.journal.verify(previous)["generation"] == 1
    online(a, b)
    assert b.pipe.study_records.read(b.pipe, previous)
    assert not any(f.exists() for f in old_files)
    assert a.pipe.tip == b.pipe.tip and a.pipe.state["previous"] == selected
    assert a.status()["synced"] and b.status()["synced"]
    assert a.pipe._transfers is b.pipe._transfers is None


def test_missing_assignment_reply_does_not_start_a_blind_upload(sessions, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    operations = []

    def offline(agent, op, *args, **kwargs):
        operations.append(op)
        raise TimeoutError

    monkeypatch.setattr(a.wire, "call", offline)
    digest = a.pipe.state["digests"][1]
    with pytest.raises(TimeoutError):
        a.pipe._install(1, digest, a.worker.read(a.pipe.space, digest), [b.pipe.owner])
    assert operations == ["shared/check"] and a.status()["peers"] == 2


def test_opted_in_readers_rotate_after_rejection_and_release_on_stop(sessions):
    a, b, _ = sessions
    for p in (a, b):
        p.job = dict(status="running")
    online(a, b)
    first, second = sorted((a, b), key=lambda p: p.pipe.owner)
    assert first._reader_turn() and not second._reader_turn()
    first._attempts += 1
    first._probe([])
    assert not first._reader_turn() and second._reader_turn()
    second.job = dict(status="stopping")
    second._probe([])
    assert first._reader_turn()


def test_automatic_growth_convergence_and_online_chat(sessions):
    a, b, c = sessions
    for p in sessions:
        assert p.status()["job"] == {"status": "idle"} and p.status()["synced"]
        assert "role" not in p.status() and "owner" not in p.model
        for path in ("start", "join", "leave", "grow", "rollback"):
            with pytest.raises(ValueError):
                p.post("/api/pool/" + path, {"confirm": True})
    assert a.pipe.tip == b.pipe.tip == c.pipe.tip
    with pytest.raises(ValueError):
        a.post("/api/pool/memory", {"memory_mib": -1})
    a.post("/api/pool/memory", {"memory_mib": 128})
    b.post("/api/pool/memory", {"memory_mib": 256})
    online(a, b)
    assert a.model == b.model and a.model["layers"] == 4
    assert a.model["capacity_bytes"] == 384*MIB
    for p in (a, b):
        assert p.status()["backed_up"] and p.status()["synced"] and not p.status()["readers"]
        assert p.worker.current_bytes < p.model["weight_bytes"]
        assert 0 < p.model["assigned_bytes"][p.pipe.owner] < p.model["weight_bytes"]
        assert all(p.worker.read(p.pipe.space, d) for d in p.pipe.state["digests"])
    assert a.post("/api/chat", CHAT) == b.post("/api/chat", CHAT)
    assert any(op == "shared/forward" for op, _, _ in b.wire.calls)
    assert all(CHAT["prompt"].encode() not in data and "prompt" not in meta
               for _, meta, data in b.wire.calls)
    online(a, b, c)
    # Peers rejoin placement on the status exchange after verifying growth.
    for participant in (a, b, c):
        participant.refresh(participant.wire.refresh())
    assert a.model == b.model == c.model and a.model["layers"] == 5
    assert all(len(row) >= 2 for row in a.model["placements"])
    online(c, b)
    assert b.model == c.model and c.model["layers"] == 5
    online(a, b, c)
    assert a.model == b.model == c.model and a.model["layers"] == 5
    assert restart(a).worker.budget == 128*MIB


def test_chat_fetches_latest_before_the_next_heartbeat_and_preserves_history(sessions, tmp_path):
    a, b, c = sessions
    online(a, b)
    original = b.pipe.tip
    result = a.train_once(tmp_path / "lesson")
    assert result["accepted"] and result["generation"] == 1 and b.pipe.tip == original
    assert a.pipe.journal.read(a.pipe.tip)["previous"] == original
    reply = b.post("/api/chat", CHAT)
    assert reply["revision"] == a.pipe.tip and reply["generation"] == 1 and reply["peers"] == 2
    assert b.pipe.journal.verify(reply["revision"])["author"] == a.pipe.owner
    online(b)
    assert b.status()["peers"] == 1 and not b.status()["backed_up"]
    assert b.post("/api/chat", CHAT) == dict(reply, peers=1)
    assert b.train_once(tmp_path / "lesson")["generation"] == 2
    new = b.pipe.tip
    assert b.pipe.journal.read(new)["previous"] == reply["revision"]
    online(a, b, c)
    for participant in (a, b, c):
        participant.refresh(participant.wire.refresh())
    assert a.model == b.model == c.model and c.model["generation"] == 2
    assert c.pipe.journal.read(new)["author"] == b.pipe.owner
    assert c.pipe.journal.read(c.pipe.tip)["previous"] == new


def test_disappearing_author_before_poll_and_restarting_receiver(sessions, tmp_path):
    a, b, _ = sessions
    online(a, b)
    a.train_once(tmp_path / "lesson")
    assert b.pipe.tip != a.pipe.tip
    b = restart(b)
    online(b)
    assert b.pipe.tip == a.pipe.tip
    assert b.status()["synced"] and b.model["generation"] == 1
    assert b.job["status"] == "idle" and b.post("/api/chat", CHAT)["peers"] == 1


def test_partition_chooses_best_verified_branch_and_keeps_both(sessions, tmp_path):
    from velveteen.shared_history import rank
    a, b, _ = sessions
    for p, lr in [(a, .01), (b, .02)]:
        online(p)
        assert p.train_once(tmp_path / "lesson", lr=lr)["accepted"]
    tips = {p.pipe.tip for p in (a, b)}
    best = min((a, b), key=lambda p: rank(p.pipe.tip, p.pipe.state)).pipe.tip
    assert len(tips) == 2
    online(a, b)
    assert a.pipe.tip == b.pipe.tip
    assert a.pipe.journal.read(a.pipe.tip)["previous"] == best
    for tip in tips:
        assert any(p.pipe.journal.read(tip)["generation"] == 1 for p in (a, b) if p.pipe.journal._path(tip).exists())


def test_simultaneous_learners_can_both_sign_and_converge(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    parent = a.pipe.tip
    barrier = Barrier(2, timeout=30)
    for peer in (a, b):
        commit = peer.pipe._commit

        def concurrent(state, action, original=commit, **evidence):
            if action == "train":
                barrier.wait()
            return original(state, action, **evidence)

        monkeypatch.setattr(peer.pipe, "_commit", concurrent)
    with ThreadPoolExecutor(max_workers=2) as threads:
        jobs = [threads.submit(p.train_once, tmp_path / "lesson", lr=lr) for p, lr in [(a, .01), (b, .02)]]
        assert all(job.result(timeout=60)["accepted"] for job in jobs)
    assert a.pipe.tip != b.pipe.tip
    for p in (a, b):
        assert p.pipe.state["previous"] == parent and p.pipe.state["author"] == p.pipe.owner
        assert not p.worker.tapes
    winner = min((a, b), key=lambda p: p.pipe.state["loss"]).pipe.tip
    online(a, b)
    assert a.pipe.tip == b.pipe.tip == winner


def test_unverified_values_and_missing_shards_cannot_replace_the_model(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    saved = b.pipe.tip
    a.train_once(tmp_path / "lesson")
    with monkeypatch.context() as m:
        m.setattr(b.pipe, "_measure", lambda state: 999.)
        b.refresh(b.wire.refresh())
    assert b.pipe.tip == saved and b.status()["warning"]
    b.pipe._score = None
    d = a.pipe.state["digests"][-1]
    b.worker._path(b.pipe.space, d).unlink()
    online(b)
    assert b.pipe.tip == saved and b.status()["warning"]
    online(a, b)
    assert b.pipe.tip == a.pipe.tip


def test_incompatible_or_stale_peers_cannot_request_computation_or_downloads(sessions):
    a, b, c = sessions
    online(a, b)
    for op in ("capacity", "join", "offer", "shared/forward", "shared/record", "shared/backup"):
        with pytest.raises(ValueError):
            a.handle(c.pipe.owner, op, {"genesis": a.pipe.space})
    with pytest.raises(ValueError):
        a.handle(c.pipe.owner, "shared/status", dict(c._hello(), genesis=c.pipe.owner))
    with pytest.raises(ValueError):
        a.handle(b.pipe.owner, "shared/training", b._hello())
    assert a.job["status"] == "idle"
    a.online[b.pipe.owner] = (0, b._hello())
    with pytest.raises(ValueError):
        a.handle(b.pipe.owner, "shared/capacity", b._hello())


def test_training_consent_and_cancellation(sessions, monkeypatch):
    host, guest, _ = sessions
    online(host, guest)
    model = host.model
    for body in ({}, {"confirm_train": True}, {"confirm_internet": True}):
        with pytest.raises(ValueError):
            host.post("/api/training", body)
    ready = Event()
    def train(pipe, identity, evaluation, **kwargs):
        assert kwargs["steps"] == 0 and kwargs["discover_books"]
        ready.set()
        kwargs["cancel"].wait(timeout=8)
        raise InterruptedError()
    monkeypatch.setattr(parallel_pool, "train", train)
    job = host.post("/api/training", {"confirm_train": True, "confirm_internet": True})
    assert ready.wait(timeout=3)
    guest.refresh(guest.wire.refresh())
    assert guest.status()["readers"] == 1 and guest.job["status"] == "idle"
    with pytest.raises(ValueError):
        host.post("/api/training/stop", {"job_id": "wrong"})
    with pytest.raises(ValueError):
        host.post("/api/pool/leave", {"confirm": True})
    host.post("/api/training/stop", {"job_id": job["id"]})
    host.training_thread.join(3)
    assert host.job["status"] == "cancelled" and host.model == model


def test_real_reader_only_contacts_mirror_on_the_computer_that_pressed_train(sessions, mirror, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    a.post("/api/chat", CHAT)
    mirror.index.assert_not_called()
    mirror.fetch.assert_not_called()
    finished = ReadingProgress.finish

    def one_lesson(progress, page, accepted):
        updated = finished(progress, page, accepted)
        b.cancel.set()
        return updated

    monkeypatch.setattr(ReadingProgress, "finish", one_lesson)
    b.post("/api/training", {"confirm_train": True, "confirm_internet": True})
    b.training_thread.join(45)
    assert b.job["status"] == "cancelled" and b.job["progress"]["status"] == "completed"
    assert b.job["progress"]["provenance"]["book"]["source_id"] == "pg-book-123"
    assert b.job["progress"]["reading"]["position"] == b.pipe.config.context_length
    assert b.job["reader"]["key"] == "pg-book-123" and b.job["reader"]["title"]
    assert mirror.fetch.call_count == 1 and b.pipe.root in mirror.fetch.call_args.args[1].parents
    assert (b.pipe.root / "books.sqlite3").is_file()
    assert not (a.pipe.root / "books.sqlite3").exists() and a.job["status"] == "idle"
    assert restart(b).status()["readers"] == 0


def test_new_tied_host_fetches_a_trained_head_before_install(sessions, tmp_path):
    a, b, _ = sessions
    online(a)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    b.worker.budget *= 2
    assert not b.worker._path(b.pipe.space, a.pipe.state["digests"][0]).exists()
    b.wire.instances[b.pipe.owner] = b
    b.refresh(b.wire.refresh())
    assert b.model["placements"][0] == [b.pipe.owner]
    assert b.model["generation"] == 1 and b.model["previous"] == a.pipe.tip


def test_missing_cold_backup_is_checked_and_repaired_without_reassignment(sessions):
    a, b, _ = sessions
    online(a, b)
    state = a.pipe.state
    index = next(i for i, row in enumerate(state["placements"]) if a.pipe.owner in row)
    digest = state["digests"][index]
    cold = b.worker._path(b.pipe.space, digest)
    assert cold.is_file() and a.status()["backed_up"]
    cold.unlink()
    a.refresh(a.wire.refresh())
    assert cold.is_file() and a.status()["backed_up"] and a.pipe.state is state
    assert b.worker.read(b.pipe.space, digest) == a.worker.read(a.pipe.space, digest)
    b.wire.calls.clear()
    b.refresh(b.wire.refresh())
    assert not any(op == "shared/backup" for op, _, _ in b.wire.calls)


def test_rejoin_can_verify_newer_tip_when_an_old_layer_is_unavailable(sessions, tmp_path):
    a, b, _ = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson")["generation"] == 1
    online(a, b)
    digest = b.pipe.state["digests"][1]
    online(a)
    assert a.train_once(tmp_path / "lesson")["generation"] == 2
    assert digest != a.pipe.state["digests"][1]
    # Simulate the remaining copies of one obsolete digest being unreachable.
    for peer in (a, b):
        peer.worker._path(peer.pipe.space, digest).unlink()
    returning = restart(b)
    assert not returning.pipe.ready and returning.model["generation"] == 1
    returning.wire.instances[returning.pipe.owner] = returning
    returning.refresh(returning.wire.refresh())
    assert returning.pipe.ready and returning.pipe.tip == a.pipe.tip
    assert returning.model["generation"] == 2 and returning.status()["backed_up"]


def test_loopback_only_and_no_static_traversal(sessions):
    with ThreadingHTTPServer(("127.0.0.1", 0), ParallelHandler) as server:
        server.pool = sessions[0]
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for path in ("/", "/parallel.js", "/parallel.css", "/api/pool", "/api/health"):
                with urlopen(base + path, timeout=5) as reply:
                    assert "frame-ancestors 'none'" in reply.headers["Content-Security-Policy"]
                    data = reply.read()
                    assert data
                    if path == "/api/pool":
                        info = json.loads(data)
                        assert info["network_generation"] == info["model"]["generation"] == 0
            for path, headers, expected in (("/../identity", {}, 404), ("/api/peer", {}, 404),
                                            ("/api/health", {"Host": "example.invalid"}, 403)):
                with pytest.raises(HTTPError) as err:
                    urlopen(Request(base + path, headers=headers), timeout=5)
                assert err.value.code == expected
            for origin in ("https://example.invalid", base):
                req = Request(base + "/api/pool/refresh", headers={"Content-Type": "application/json",
                              "Origin": origin}, data=b"{}")
                if origin != base:
                    with pytest.raises(HTTPError) as err:
                        urlopen(req, timeout=5)
                    assert err.value.code == 403
                else:
                    with urlopen(req, timeout=10) as reply:
                        assert json.loads(reply.read())["synced"]
        finally:
            server.shutdown()
            thread.join(3)


def test_solo_restart_and_isolation_from_previous_workspace(sessions):
    first = sessions[0]
    saved = first.model
    legacy = first.root.parent / "session/head.json"
    legacy.parent.mkdir()
    legacy.write_text("untouched")
    again = restart(first)
    assert again.model == saved and again.pipe.tip == first.pipe.tip
    assert again.worker.current_bytes == saved["weight_bytes"]
    assert isinstance(again.post("/api/chat", CHAT)["text"], str)
    assert legacy.read_text() == "untouched"
    again.close()


def test_network_generation_precedes_weights_and_survives_disconnection(sessions, tmp_path, monkeypatch):
    source, newcomer, relay = sessions
    online(source)
    for generation in (1, 2):
        assert source.train_once(tmp_path / "lesson")["generation"] == generation
        assert source.status()["network_generation"] == generation
    saved = source.pipe.tip
    with monkeypatch.context() as m:
        def unavailable(*args):
            raise ValueError("unavailable shards")
        m.setattr(newcomer.pipe, "adopt", unavailable)
        newcomer.wire.instances[newcomer.pipe.owner] = newcomer
        newcomer.refresh(newcomer.wire.refresh())
    state = newcomer.status()
    assert state["network_generation"] == 2 and state["model"]["generation"] == 0
    assert state["job"]["status"] == "idle" and not state["readers"]
    assert not (newcomer.pipe.root / "books.sqlite3").exists()
    assert newcomer.pipe.journal.verify(saved)["generation"] == 2

    # A peer with only the signed records can relay this progress even
    # after a restart. Its counter must never nominate a model for chat.
    restored = restart(newcomer)
    online(restored, relay)
    assert restored.status()["network_generation"] == relay.status()["network_generation"] == 2
    assert relay.model["generation"] == restored.model["generation"] == 0
    assert relay.post("/api/chat", CHAT)["generation"] == 0
    assert relay.pipe.journal.verify(saved)["generation"] == 2
    online(relay)
    assert relay.status()["network_generation"] == 2
    online(source, relay)
    assert relay.status()["network_generation"] == relay.model["generation"] == 2


def test_replayed_announcement_replicas_and_growth_do_not_increment_progress(sessions, tmp_path):
    a, b, c = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    assert b.status()["network_generation"] == 1 and b.model["generation"] == 0
    a.announce(a.pipe.tip, a.pipe.journal.raw(a.pipe.tip))
    assert b.status()["network_generation"] == 1
    online(a, b, c)
    assert all(p.status()["network_generation"] == 1 and p.model["layers"] == 5 for p in sessions)
    assert c.train_once(tmp_path / "lesson")["accepted"]
    assert all(p.status()["network_generation"] == 2 for p in sessions)


def test_progress_rejects_bare_numbers_malformed_history_and_invalid_cache(sessions, tmp_path, monkeypatch):
    from velveteen import enrollment as en
    from velveteen.dataset import canonical_json
    from velveteen.shared_history import DOMAIN
    from velveteen.parallel_worker import content
    a, b, _ = sessions
    online(a)
    a.train_once(tmp_path / "lesson")
    forged = dict(a.pipe.journal.read(a.pipe.tip), generation=999)
    raw = canonical_json(dict(body=forged, signature=en.sign(a.pipe.key, DOMAIN, forged)))
    tip = content(raw)
    # Even a correctly signed event cannot skip its intervening parents.
    with monkeypatch.context() as m:
        original = a.pipe.journal.page
        m.setattr(a.pipe.journal, "page", lambda key, stop: raw if key == tip else original(key, stop))
        m.setattr(a, "_hello", lambda: dict(b._hello(), history_tip=tip, network_generation=123456))
        b.wire.instances[b.pipe.owner] = b
        b.refresh(b.wire.refresh())
        assert any(op == "shared/record" and meta["tip"] == tip for op, meta, _ in b.wire.calls)
        assert b.status()["network_generation"] == 0
        assert not b.pipe.journal._path(tip).exists()
    online(a, b)
    assert b.status()["network_generation"] == 1
    for invalid in [123456, {"generation": 999}, tip, "../unsafe", "x" * 256]:
        b._progress_path.write_text(json.dumps(invalid))
        assert restart(b).status()["network_generation"] == 1


def test_chat_uses_latest_verified_generation_even_when_shorter_branch_scores_better(sessions, tmp_path):
    a, b, c = sessions
    online(a)
    for _ in range(2):
        assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    online(b)
    assert b.train_once(tmp_path / "lesson", lr=.02)["accepted"]
    assert b.pipe.state["loss"] < a.pipe.state["loss"]
    older = b.pipe.tip
    a.wire.instances[a.pipe.owner] = a
    reply = b.post("/api/chat", CHAT)
    assert reply["network_generation"] == reply["generation"] == 2
    assert b.pipe.journal.verify(older)["generation"] == 1
    online(a, b)
    assert a.model["generation"] == b.model["generation"] == 2
    assert a.status()["network_generation"] == b.status()["network_generation"] == 2
    online(restart(a), c)
    assert c.status()["network_generation"] == 2 and c.post("/api/chat", CHAT)["generation"] == 2


def test_long_relayed_history_is_paged_and_counted_without_adopting_synthetic_weights(sessions, tmp_path):
    from velveteen import enrollment as en
    from velveteen.shared_history import MAX_PAGE_RECORDS, MAX_RECORD
    a, b, _ = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    online(a, b)
    start = tip = a.pipe.tip
    journal = a.pipe.journal
    parent = journal.read(start)
    # Synthetic signed evidence exercises long replay only. Never supply
    # these non-existent weights as a candidate for the selected model.
    for i in range(2, 157):
        evidence = dict(parent["evidence"], before=parent["loss"], after=parent["loss"] - .0001)
        state = dict(parent, generation=i, digests=[en.digest([i, j]) for j in range(len(parent["digests"]))])
        tip, parent = journal.append(tip, state, "train", a.pipe.key, **evidence)
    assert len(journal.page(tip, start).split(b"\n")) == MAX_PAGE_RECORDS
    assert len(journal.page(tip, start)) <= MAX_RECORD
    a._observe(tip, journal.verify(tip))
    b.wire.calls.clear()
    b.refresh(b.wire.refresh())
    calls = [meta for op, meta, _ in b.wire.calls if op == "shared/record"]
    assert len(calls) == 3 and all(m["until"] == start for m in calls)
    assert b.status()["network_generation"] == 156 and b.model["generation"] == 1
    assert b.pipe.tip == start and b.pipe.journal.verify(tip)["generation"] == 156


def test_history_only_timeouts_are_off_the_chat_path_and_retried_with_backoff(sessions, monkeypatch):
    a, b, c = sessions
    online(a, b, c)
    missing = "sha256:" + "f" * 64
    meta = dict(a._hello(), history_tip=missing)
    monkeypatch.setattr(a, "_hello", lambda: meta)
    original = b.wire.call
    attempts = []
    def measured(agent, op, meta, *args, **kwargs):
        if op == "shared/record" and meta["tip"] == missing:
            assert not b.operation.locked() and kwargs["timeout"] == 4
            attempts.append(agent)
            raise TimeoutError
        return original(agent, op, meta, *args, **kwargs)
    monkeypatch.setattr(b.wire, "call", measured)
    assert b.post("/api/chat", CHAT)["generation"] == 0 and not attempts
    b.refresh(b.wire.refresh())
    b.refresh(b.wire.refresh())
    assert attempts == [a.pipe.owner]
    assert b.status()["synced"] and b.status()["network_generation"] == 0


def test_old_and_new_record_formats_interoperate(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a)
    for _ in range(2):
        a.train_once(tmp_path / "lesson")
    tip = a.pipe.tip
    a._remember(b.pipe.owner, b._hello())
    request = dict(genesis=a.pipe.space, tip=tip)
    assert a.handle(b.pipe.owner, "shared/record", request) == ({}, a.pipe.journal.raw(tip))
    original = a.handle

    def old_handler(agent, op, meta, data=b""):
        if op == "shared/record":
            meta = {k: v for k, v in meta.items() if k != "until"}
        return original(agent, op, meta, data)
    monkeypatch.setattr(a, "handle", old_handler)
    b.wire.instances[b.pipe.owner] = b
    b.refresh(b.wire.refresh())
    assert b.status()["network_generation"] == b.model["generation"] == 2
    assert len([op for op, _, _ in b.wire.calls if op == "shared/record"]) == 2


def test_reader_keeps_the_last_decision_until_the_book_changes(sessions, monkeypatch):
    host, _, _ = sessions
    online(host)
    initial = dict(position=0, total=23, attempted=0, accepted=0, lr=.01)
    first = dict(status="training", book_id="pg-book-1", title="First", reading=initial)
    rejected = dict(initial, position=16, attempted=1, lr=.005)
    finished = dict(rejected, position=23, attempted=2, accepted=1)
    second = dict(first, book_id="pg-book-2", title="Second", reading=dict(initial, total=42, lr=.005))
    snapshots = []

    def train(*args, report, **kwargs):
        report(first)
        report(dict(status="completed", accepted=False, reading=rejected))
        report(dict(first, reading=rejected))
        report(dict(status="evaluating", phase="during book review", window=1, windows=3))
        snapshots.append(host.status()["job"])
        report(dict(status="completed", accepted=True, reading=finished))
        report(dict(status="discovering"))
        snapshots.append(host.status()["job"])
        report(second)

    monkeypatch.setattr(parallel_pool, "train", train)
    host.post("/api/training", {"confirm_train": True, "confirm_internet": True})
    host.training_thread.join(3)
    assert host.job["status"] == "completed"
    evaluating, discovering = snapshots
    assert evaluating["reading"] == dict(rejected, last_accepted=False)
    assert discovering["reader"]["key"] == first["book_id"]
    assert discovering["reading"] == dict(finished, last_accepted=True)
    assert host.job["reader"]["key"] == second["book_id"]
    assert host.job["reading"] == second["reading"] and "last_accepted" not in second["reading"]
