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
from velveteen.book_discovery import BookDiscovery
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
    finished = BookDiscovery.complete

    def one_lesson(books):
        finished(books)
        b.cancel.set()

    monkeypatch.setattr(BookDiscovery, "complete", one_lesson)
    b.post("/api/training", {"confirm_train": True, "confirm_internet": True})
    b.training_thread.join(45)
    assert b.job["status"] == "cancelled" and b.job["progress"]["status"] == "completed"
    assert b.job["progress"]["provenance"]["book"]["source_id"] == "pg-book-123"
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
                    assert reply.read()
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
