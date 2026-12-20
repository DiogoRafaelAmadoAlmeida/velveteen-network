"""Isolated API and assignment tests. Native Holochain is covered by the private drill."""
from threading import Event, Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json

import pytest
import torch

from velveteen import parallel_pool
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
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

    def call(self, agent_id, op, meta, data=b"", *, timeout=None):
        self.calls.append((op, meta, data))
        return self.instances[agent_id].handle(self.agent_id, op, meta, data)


@pytest.fixture
def sessions(tmp_path):
    tok = ByteBPETokenizer.train(["The apple is red. " * 20], vocab_size=280)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=3, n_heads=4, context_length=16)
    model = VelveteenLM(cfg)
    seed = tmp_path / "source"
    tok.save(seed / "tokenizer.json")
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, cfg, {},
                    tok.tokenizer_id, "training", "data", {})
    instances = {}
    for n in range(3):
        root = tmp_path / str(n)
        key = root / "identity"
        identity = create_identity(key)["agent_id"]
        w = Worker(root / "shards", MIB, allow_training=True)
        pool = Pool(root, key, w, seed, root / "test")
        pool.connect(Calls(identity, instances))
        instances[identity] = pool
    yield list(instances.values())
    for p in instances.values():
        p.close()


def test_explicit_join_guest_chat_growth_and_restart(sessions):
    host, guest, other = sessions
    for p in sessions:
        assert p.status()["job"] == {"status": "idle"} and p.role == "available"
    with pytest.raises(ValueError):
        host.post("/api/pool/start", {"memory_mib": -1})
    first = host.post("/api/pool/start", {"memory_mib": 128})["model"]
    guest.refresh(guest.wire.instances)
    assert guest.offers == [host.host]
    with pytest.raises(ValueError):
        guest.post("/api/pool/join", {"host": host.host})
    join = dict(host=host.host, consent=True, memory_mib=256)
    guest.post("/api/pool/join", join)
    assert guest.worker.budget == 256*MIB
    with pytest.raises(ValueError):
        guest.handle(other.pipe.owner, "capacity", {})
    host.refresh(host.wire.instances)
    guest.refresh(guest.wire.instances)
    assert guest.model == host.model
    assert host.model["layers"] == first["layers"] + 1
    assert set(host.model["assigned_bytes"]) == {host.host, guest.pipe.owner}
    assert host.model["capacity_bytes"] == 384*MIB
    assert guest.worker.current_bytes < host.model["weight_bytes"]
    assert not guest.pipe.path.exists() and not other.worker.used
    with pytest.raises(ValueError):
        host.handle(other.pipe.owner, "head", {"model_id": host.model["model_id"]})
    request = {"prompt": "One public apple", "max_new_tokens": 2}
    assert guest.post("/api/chat", request) == host.post("/api/chat", request)
    assert any(op == "predict" for op, _, _ in guest.wire.calls)
    assert all(request["prompt"].encode() not in data and "prompt" not in meta
               for _, meta, data in guest.wire.calls)
    with pytest.raises(ValueError):
        guest.post("/api/training", {"confirm_train": True, "confirm_internet": True})
    # A saved placement never grants permission to exchange fresh activations.
    host.pipe.wire.members[guest.pipe.owner] = 0
    before = len(host.wire.calls)
    with pytest.raises(RuntimeError, match="stage"):
        host.post("/api/chat", request)
    assert len(host.wire.calls) == before
    guest.refresh(guest.wire.instances)
    assert guest.pipe.owner in host.pipe.wire.refresh()
    for p in (guest, host):
        p.post("/api/pool/leave", {"confirm": True})
        assert p.worker.current_bytes == 0 and p.role == "available"
        assert guest.pipe.owner not in host.pipe.wire.refresh()
    previous = host.post("/api/pool/start", {})["model"]
    assert previous["layers"] == first["layers"] + 1
    again = Pool(host.pipe.root.parent, host.identity, host.worker, host.seed, host.evaluation)
    assert again.role == "host" and again.worker.budget == 128*MIB
    assert again.model["model_id"] == previous["model_id"]
    assert again.job == {"status": "idle"}


def test_training_consent_and_cancellation(sessions, monkeypatch):
    host, *_ = sessions
    model = host.post("/api/pool/start", {})["model"]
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
    with pytest.raises(ValueError):
        host.post("/api/training/stop", {"job_id": "wrong"})
    with pytest.raises(ValueError):
        host.post("/api/pool/leave", {"confirm": True})
    host.post("/api/training/stop", {"job_id": job["id"]})
    host.training_thread.join(3)
    assert host.job["status"] == "cancelled" and host.model == model
    assert host.post("/api/pool/grow", {"confirm": True})["model"]["layers"] == model["layers"] + 1
    assert host.post("/api/pool/rollback", {"confirm": True})["model"]["model_id"] == model["model_id"]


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
                req = Request(base + "/api/pool/start", headers={"Content-Type": "application/json",
                              "Origin": origin}, data=b"{}")
                if origin != base:
                    with pytest.raises(HTTPError) as err:
                        urlopen(req, timeout=5)
                    assert err.value.code == 403
                else:
                    with urlopen(req, timeout=10) as reply:
                        assert json.loads(reply.read())["role"] == "host"
        finally:
            server.shutdown()
            thread.join(3)


def test_solo_restart_finishes_placement_before_first_chat(sessions, monkeypatch):
    first = sessions[0]
    saved = first.post("/api/pool/start", {})["model"]
    fresh_worker = Worker(first.worker.root, first.worker.budget, allow_training=True)
    again = Pool(first.pipe.root.parent, first.identity, fresh_worker, first.seed, first.evaluation)
    assert again.model["capacity_bytes"] == first.worker.budget
    assert fresh_worker.current_bytes == saved["weight_bytes"]
    assert again.model["model_id"] == saved["model_id"]
    assert again.pipe.tip == first.pipe.tip
    again.connect(first.wire)
    def unexpected():
        pytest.fail("the first heartbeat competes with chat for a solo placement")
    monkeypatch.setattr(again.pipe, "rebalance", unexpected)
    again.refresh(first.wire.instances)
    assert isinstance(again.post("/api/chat", {"prompt": "Hello", "max_new_tokens": 2})["text"], str)
    again.close()
