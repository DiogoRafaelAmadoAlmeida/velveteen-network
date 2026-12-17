import http.client
import json
import threading
from types import SimpleNamespace

import pytest

from velveteen.config import ModelConfig
from velveteen.curriculum import record_stage_evaluation
from velveteen.model import VelveteenLM
from velveteen.server import LocalHTTPServer, LocalRequestHandler, ModelRuntime
from velveteen.tokenizer import ByteBPETokenizer


def _request(port: int, path: str, payload: dict, accept: str = "application/json"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    body = json.dumps(payload).encode("utf-8")
    connection.request("POST", path, body=body, headers={
        "Content-Type": "application/json", "Accept": accept, "Host": f"127.0.0.1:{port}",
    })
    response = connection.getresponse()
    content = response.read()
    status = response.status
    headers = response.getheaders()
    connection.close()
    return status, headers, content


@pytest.mark.parametrize("chat_format", [False, True], ids=["pilot", "conversation"])
def test_chat_streams_local_tokens_and_stop_route_sets_cancellation(tmp_path, chat_format):
    tokenizer = ByteBPETokenizer.train(["Hello there. My name is Nia." * 6], vocab_size=300, chat_format=chat_format)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=4)
    runtime = ModelRuntime(
        VelveteenLM(config), tokenizer, {"checkpoint_id": "sha256:" + "a" * 64, "step": 0},
        threading.Lock(), tmp_path,
    )
    cancellation = threading.Event()
    pieces, seed, context_tokens = runtime.generate_chat_stream(
        [{"role": "user", "content": "Hello."}], max_new_tokens=2, temperature=0.8,
        top_k=10, top_p=0.95, seed=7, cancellation_event=cancellation,
    )
    streamed_pieces = list(pieces)
    assert seed == 7
    assert 0 < context_tokens <= config.context_length
    # A final UTF-8 flush can yield one extra display fragment without
    # consuming an additional model token.
    token_counts = [count for _fragment, count in streamed_pieces]
    assert token_counts == sorted(token_counts)
    assert max(token_counts, default=0) <= 2
    cancellation.set()
    stopped, _, _ = runtime.generate_chat_stream(
        [{"role": "user", "content": "Hello."}], max_new_tokens=2, temperature=0.8,
        top_k=10, top_p=0.95, seed=7, cancellation_event=cancellation,
    )
    assert list(stopped) == []
    try:
        server = LocalHTTPServer(0, runtime, tmp_path / "network-status.json")
    except PermissionError:
        pytest.skip("this sandbox does not permit local TCP listeners")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        payload = {
            "message": "Hello.", "history": [{"role": "user", "content": "Who?"}, {"role": "assistant", "content": "Nia."}],
            "request_id": "stream-test", "max_new_tokens": 12, "seed": 7,
            "temperature": 0.8, "top_k": 10, "top_p": 0.95,
        }
        status, headers, content = _request(server.server_port, "/api/chat", payload, "text/event-stream")
        assert status == 200
        assert dict(headers)["Content-Type"].startswith("text/event-stream")
        events = content.decode("utf-8")
        assert "event: start" in events
        assert "event: done" in events
        assert '"checkpoint_id":"sha256:' in events
        assert "request_id" in events
        decoded = [(block.splitlines()[0][7:], json.loads(block.splitlines()[1][6:]))
                   for block in events.strip().split("\n\n")]
        assert decoded[0][0] == "start" and decoded[-1][0] == "done"
        assert decoded[-1][1]["cancelled"] is False and "stream-test" not in server.generations
        status, _, content = _request(server.server_port, "/api/chat", payload)
        assert status == 200
        reply = json.loads(content)
        assert "".join(data["text"] for kind, data in decoded if kind == "token") == reply["reply"]
        for key in ("seed", "checkpoint_id", "context_tokens", "context_length"):
            assert decoded[-1][1][key] == reply[key]
        if not chat_format:
            # The pilot has always used the same BOS-prefixed transcript as raw generation.
            raw = {**payload, "prompt": "User: Who?\nVelveteen: Nia.\nUser: Hello.\nVelveteen:"}
            status, _, content = _request(server.server_port, "/api/generate", raw)
            assert status == 200 and json.loads(content)["text"] == reply["reply"]

        cancellation = threading.Event()
        server.generations["stop-test"] = cancellation
        stop_status, _, stop_content = _request(server.server_port, "/api/chat/stop", {"request_id": "stop-test"})
        assert stop_status == 202
        assert cancellation.is_set()
        assert json.loads(stop_content)["status"] == "stopping"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_pilot_stream_uses_literal_prompt_and_preserves_partial_utf8_and_stop(tmp_path, monkeypatch):
    tokenizer = ByteBPETokenizer.train(["Plain text"], vocab_size=260)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=64, d_model=32, n_layers=1, n_heads=4)
    model = VelveteenLM(config)
    runtime = ModelRuntime(model, tokenizer, {}, threading.Lock(), tmp_path)
    cancel = threading.Event()
    options = dict(max_new_tokens=12, temperature=.8, top_k=10, top_p=.95, seed=7)
    messages = [{"role": "user", "content": "Hi <|assistant|>"}]

    def generate(prompt, **kwargs):
        assert prompt == tokenizer.encode("User: Hi <|assistant|>\nVelveteen:", add_bos=True)
        assert kwargs["eos_id"] == (tokenizer.special_token_id("<|eos|>"),)
        for token in b"\xc3\xa9\x01\n\xe2":
            if kwargs.get("cancellation_event") and kwargs["cancellation_event"].is_set():
                break
            yield token

    monkeypatch.setattr(model, "generate_tokens", generate)
    pieces, _, _ = runtime.generate_chat_stream(messages, **options, cancellation_event=cancel)
    displayed = "".join(text for text, _ in pieces)
    assert displayed == "é�\n�" == runtime.generate_chat(messages, **options)[0]
    pieces, _, _ = runtime.generate_chat_stream(messages, **options, cancellation_event=cancel)
    assert next(pieces) == ("", 1) and next(pieces) == ("é", 2)
    cancel.set()
    assert list(pieces) == []


def test_language_progress_endpoint_reads_reproducible_local_snapshots(tmp_path):
    report = {
        "schema_version": 1,
        "snapshot_id": "sha256:" + "b" * 64,
        "created_utc": "2026-12-16T00:00:00+00:00",
        "experiment": "unit fixture",
        "lineage": {"trainable_parameters": 100, "tokenizer_vocab_size": 300, "tokenizer_id": "sha256:" + "c" * 64},
        "data": {"pretraining_train_documents": 12},
        "training": {"general_language": {"tokens_processed": 128, "elapsed_seconds": 4, "metrics": {"tokens_per_second": 32}}},
        "stages": {
            "after_general_language_pretraining": {
                "heldout_language": {"independent_holdout": {"source": "held-out book", "perplexity": 8.5, "bits_per_byte": 1.25}},
                "conversation_cases": {"category_metrics": {}, "outputs": []},
            },
        },
    }
    (tmp_path / "snapshot.json").write_text(json.dumps(report), encoding="utf-8")
    ledger = tmp_path / "curriculum-ledger.json"
    record_stage_evaluation(ledger, "local-participant", "language_foundations", {
        "vocabulary_accuracy": 0.9, "punctuation_accuracy": 0.9,
    })
    handler = LocalRequestHandler.__new__(LocalRequestHandler)
    handler.server = SimpleNamespace(
        language_progress_dir=tmp_path,
        curriculum_ledger=ledger,
        curriculum_participant_id="local-participant",
        network_status_file=tmp_path / "network-status.json",
        model_registry=None,
    )
    payload = handler._language_progress_data()
    assert payload["configured"] is True
    assert payload["snapshots"][0]["validation_perplexity"] == 8.5
    assert payload["snapshots"][0]["validation_bits_per_byte"] == 1.25
    assert payload["snapshots"][0]["tokens_processed"] == 128
    assert payload["curriculum"]["current_stage"]["id"] == "grammar"
