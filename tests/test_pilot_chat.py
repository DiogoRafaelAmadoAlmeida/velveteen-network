"""Loopback pilot requests with disposable weights, two test signers and synthetic evaluation claims."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Event, Thread

import pytest

from test_pilot_head import Fixture
from test_server_streaming import _request
from velveteen.checkpoint import resolve_checkpoint
from velveteen.dataset import prepare_dataset
from velveteen.generations import ActiveModelRegistry
from velveteen.learning_control import LearningControl
from velveteen.pilot import configured_head, enroll, prepare
from velveteen.server import LocalHTTPServer, ModelRuntime


@pytest.fixture
def pilot(tmp_path):
    trial = Fixture(tmp_path)
    trial.status = tmp_path / "network-status.json"
    assert configured_head(trial.status, trial.seed) is None
    prepared = prepare(trial.status, trial.seed)
    assert prepared == dict(status="waiting_for_policy", generation=0, model_id=trial.pin["model_id"])
    trial.head = configured_head(trial.status, trial.seed)
    trial.control = LearningControl(trial.head.path)
    assert not trial.control.registration.exists()
    return trial


def provision(pilot):
    def documents(label):
        source = pilot.root / (label + ".txt")
        source.write_text("\n\n".join(f"{label} story {i} about the harbour." for i in range(10)))
        target = pilot.root / label
        manifest = prepare_dataset(source, target, label, "CC0-1.0")
        return target, manifest["dataset_id"]

    training, _ = documents("training")
    evaluation, pilot.dataset = documents("evaluation")
    # The fixture's original directory supplies the test policy and its pin.
    # Enroll into the distinct head the running dashboard already follows.
    pilot.provision()
    result = enroll(pilot.status, pilot.seed, pilot.root / "policy.json",
                    (pilot.root / "policy.sha256").read_text().strip(), pilot.keys[0],
                    training, [evaluation], 2, 1)
    assert result == dict(status="enrolled", generation=0, training_enabled=False)
    assert pilot.control.registration.exists() and not pilot.control.current()["enabled"]
    pilot.registry = ActiveModelRegistry(pilot.head.path)


@contextmanager
def dashboard(pilot):
    try:
        server = LocalHTTPServer(0, None, pilot.status, model_registry=pilot.head)
    except PermissionError:
        pytest.skip("local TCP listeners not permitted")
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def health(server, status, selected):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        result = json.loads(response.read())
    finally:
        connection.close()
    if selected is None:
        assert response.status == 503 and result["error"]["code"] == "active_model_unavailable"
        return
    assert response.status == 200 and result["status"] == "ready"
    assert result["pilot"] == {"status": status, **{
        key: selected[key] for key in ("generation", "model_id", "checkpoint_id")}}
    assert result["checkpoint_id"] == selected["checkpoint_id"]
    assert result["network_model_id"] == selected["model_id"]
    assert result["generation"] == selected["generation"] == result["step"]


OPTIONS = dict(max_new_tokens=8, temperature=.8, top_k=10, top_p=.95, seed=7)


def chat(server, selected, *, stream=False):
    accept = "text/event-stream" if stream else "application/json"
    status, headers, body = _request(server.server_port, "/api/chat",
                                     dict(message="Harbour", request_id="pilot-test", **OPTIONS), accept)
    if selected is None:
        assert status == 503 and json.loads(body)["error"]["code"] == "active_model_unavailable"
        return
    assert status == 200 and dict(headers)["Content-Type"].startswith(accept)
    if not stream:
        result = json.loads(body)
        assert result["checkpoint_id"] == selected["checkpoint_id"]
        return result["reply"]
    events = []
    for block in body.decode().strip().split("\n\n"):
        event, payload = block.split("\n", 1)
        events.append((event.removeprefix("event: "), json.loads(payload.removeprefix("data: "))))
    assert events[0][0] == "start" and events[-1][0] == "done"
    assert not events[-1][1]["cancelled"]
    for _, metadata in (events[0], events[-1]):
        assert metadata["checkpoint_id"] == selected["checkpoint_id"]
    return "".join(data["text"] for kind, data in events if kind == "token")


def test_pilot_stream_keeps_its_snapshot_while_ordinary_chat_moves_to_next_approval(pilot, monkeypatch):
    with dashboard(pilot) as server:
        health(server, "waiting_for_policy", pilot.pin)
        assert chat(server, pilot.pin) == chat(server, pilot.pin, stream=True)
        provision(pilot)
        health(server, "seed", pilot.pin)
        first = pilot.advance("v1")
        health(server, "approved", first)
        first_reply = chat(server, first)
        old = server.runtime
        entered, resume = Event(), Event()
        generate = old.model.generate_tokens

        def paused(*args, **kwargs):
            entered.set()
            assert resume.wait(10)
            yield from generate(*args, **kwargs)

        monkeypatch.setattr(old.model, "generate_tokens", paused)
        with ThreadPoolExecutor(max_workers=1) as pool:
            in_flight = pool.submit(chat, server, first, stream=True)
            try:
                assert entered.wait(10)
                second = pilot.advance("v2")
                health(server, "approved", second)
                assert server.runtime is not old and server.runtime.run_dir == Path(second["run"])
                second_reply = chat(server, second)
            finally:
                resume.set()
            assert in_flight.result(timeout=10) == first_reply
        assert chat(server, second, stream=True) == second_reply
        expected, _, _ = ModelRuntime.load(Path(second["run"])).generate_chat(
            [{"role": "user", "content": "Harbour"}], **OPTIONS)
        assert second_reply == expected
        assert not pilot.control.current()["enabled"]


def test_bad_successor_keeps_last_verified_chat_until_repair_and_explicit_rollback(pilot):
    provision(pilot)
    first = pilot.advance("v1")
    with dashboard(pilot) as server:
        health(server, "approved", first)
        runtime = server.runtime
        known = chat(server, first)
        second = pilot.advance("v2")
        original = pilot.registry.path.read_bytes()
        broken = pilot.registry.read()
        broken["history"][-1]["approvals"][0]["signature"] = "ff" * 64
        pilot.registry._write(broken)
        health(server, "blocked", first)
        assert server.runtime is runtime
        assert chat(server, first) == chat(server, first, stream=True) == known
        pilot.registry.path.write_bytes(original)
        health(server, "approved", second)
        weights = resolve_checkpoint(Path(second["run"])) / "model.safetensors"
        raw = weights.read_bytes()
        weights.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        health(server, "blocked", second)
        assert chat(server, second) == chat(server, second, stream=True)
        weights.write_bytes(raw)
        health(server, "approved", second)
        pilot.registry.rollback(first["model_id"])
        health(server, "rolled_back", first)
        assert chat(server, first) == chat(server, first, stream=True) == known
        assert not pilot.control.current()["enabled"]


def test_unverified_first_load_never_falls_back_to_unchecked_weights(pilot):
    provision(pilot)
    pilot.advance("v1")
    broken = pilot.registry.read()
    broken["history"][0]["approvals"].pop()
    pilot.registry._write(broken)
    with dashboard(pilot) as server:
        health(server, None, None)
        chat(server, None)
        chat(server, None, stream=True)
        assert not server.generations
