"""A scripted transport isolates provider failure from quorum and tensor verification."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from velveteen import parallel_network
from velveteen.parallel_network import Channel
from velveteen.reduction import tensor_digest


@pytest.fixture
def retrieval(tmp_path, monkeypatch):
    weights = {"test": torch.tensor([1., 2.], dtype=torch.float64)}
    path = tmp_path / "source.safetensors"
    save_file(weights, path)
    wrong = tmp_path / "foreign.safetensors"
    save_file({"test": -weights["test"]}, wrong)
    log = []
    src = {a: {"reference": {"id": a}} for a in ("a", "b")}
    row, proof = {"tensors": tensor_digest(weights)}, {"verified": True}

    def checked(r, p, level, index):
        assert (r, p, level, index) == (row, proof, 0, 0)
        log.append("checked")

    def get(client, peer, reference):
        assert log[0] == "checked" and peer == reference["id"]
        log.append(peer)
        response = replies.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    replies = []
    red = SimpleNamespace(verify_node=checked, parent={})
    ch = SimpleNamespace(agent="reader", client=None, timeout=30, bindings={"a": "a", "b": "b"},
                         await_certificate=lambda *_: (row, proof, src),
                         transfer=SimpleNamespace(fetch=get))
    monkeypatch.setattr(parallel_network.time, "sleep", lambda _: None)
    return ch, red, log, replies, path, wrong


def test_recover_delayed_signed_provider_without_reusing_a_corrupt_sum(retrieval):
    ch, red, log, replies, good, wrong = retrieval
    replies.extend([TimeoutError("temporarily unavailable"), wrong, good])
    row, _, value = Channel.receive_sum(ch, red, 0, 0)
    assert row["tensors"] == tensor_digest(value)
    assert log == ["checked", "a", "b", "a"]


def test_alternate_provider_after_malformed_reference(retrieval):
    ch, red, log, replies, good, _ = retrieval
    replies.extend([TypeError("malformed remote reference"), good])
    Channel.receive_sum(ch, red, 0, 0)
    assert log == ["checked", "a", "b"]


def test_corrupt_sums_and_permanent_unavailability_never_pass(retrieval):
    ch, red, log, replies, _, wrong = retrieval
    replies.extend([wrong, wrong])
    with pytest.raises(RuntimeError, match="no matching certified"):
        Channel.receive_sum(ch, red, 0, 0)
    assert log == ["checked", "a", "b"]
    log.clear()
    replies.extend([TimeoutError("timed out") for _ in range(6)])
    with pytest.raises(RuntimeError, match="no matching certified"):
        Channel.receive_sum(ch, red, 0, 0)
    assert log == ["checked", "a", "b", "a", "b", "a", "b"] and not replies


def test_unverified_node_is_rejected_before_provider_contact(retrieval):
    ch, red, log, *_ = retrieval
    def reject(*_):
        raise ValueError("invalid root certificate")
    red.verify_node = reject
    with pytest.raises(ValueError, match="invalid root"):
        Channel.receive_sum(ch, red, 0, 0)
    assert not log
