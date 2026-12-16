"""The lab uses only local control sockets and native Holochain networking."""
from pathlib import Path
import sys
import types

import pytest


@pytest.fixture
def host(monkeypatch):
    folder = Path(__file__).resolve().parents[1]/"scripts"/"ci"
    monkeypatch.syspath_prepend(str(folder))
    import run_parallel
    return run_parallel


def test_private_rehearsal_never_reuses_network_seed(host):
    first = host.infrastructure(34567, None, None, None, "embedded", 3)
    second = host.infrastructure(34567, None, None, None, "standalone", 3)
    assert first[:2] == second[:2] == ("http://127.0.0.1:34567/",)*2
    assert first[2] != second[2]
    for args in [(None, None, None, None, "embedded", 1), (34567, None, None, None, "standalone", 2),
                 (34567, None, None, "parallel-"+"1"*32, "embedded", 3)]:
        with pytest.raises(ValueError):
            host.infrastructure(*args)


def test_native_infrastructure_only_for_explicit_external_trial(host):
    bootstrap = "https://private.bootstrap.example/"
    relay = "https://private.relay.example/"
    seed = "parallel-"+"a"*32
    assert host.infrastructure(None, bootstrap, relay, seed, "external", 3) == (bootstrap, relay, seed)
    for bad in (None, "http://example.org/", "https://example.org/a", "https://u:p@example.org/",
                "https://example.org/?token=x", "https://dev-test-bootstrap2.holochain.org./",
                "https://use1-1.relay.n0.iroh-canary.iroh.link./"):
        with pytest.raises(ValueError):
            host.infrastructure(None, bootstrap, bad, seed, "external", 3)
    with pytest.raises(ValueError):
        host.infrastructure(35551, bootstrap, relay, seed, "external", 3)
    with pytest.raises(ValueError):
        host.infrastructure(None, bootstrap, relay, "pilot", "external", 3)


def test_standalone_entrypoint_propagates_device_failures(monkeypatch, host):
    seen = []
    def join(args):
        seen.append(args)
        return {"stopped": True}
    monkeypatch.setitem(sys.modules, "join_parallel", types.SimpleNamespace(main=join))
    host.standalone(["--help"])
    assert seen == [["--help"]]
    def fail(_):
        raise ValueError("unapproved enrollment")
    monkeypatch.setitem(sys.modules, "join_parallel", types.SimpleNamespace(main=fail))
    with pytest.raises(ValueError, match="unapproved"):
        host.standalone([])


def test_external_open_uses_only_native_infrastructure_and_requires_manual_mode(host):
    seed = "parallel-" + "d"*32
    bootstrap, relay = "https://bootstrap.example/", "https://relay.example/"
    settings = None, bootstrap, relay, seed
    assert host.infrastructure(*settings, "external", 0, sharded=True) == (bootstrap, relay, seed)
    for mode, rounds in (("external", 2), ("external", 3), ("standalone", 0), ("embedded", 0)):
        with pytest.raises(ValueError):
            host.infrastructure(*settings, mode, rounds, sharded=True)
    for bad in ((34567, bootstrap, relay, seed), (None, bootstrap, "http://host.test/", seed),
                (None, bootstrap, relay, "pilot"), (None, None, relay, seed)):
        with pytest.raises(ValueError):
            host.infrastructure(*bad, "external", 0, sharded=True)
    with pytest.raises(ValueError):
        host.infrastructure(*settings, "external", 0)


@pytest.mark.parametrize("sharded", [False, True])
def test_lab_registration_only_retries_reads_and_checks_the_exact_author(host, tmp_path, monkeypatch, sharded):
    state = {"reads": 0, "writes": 0, "record": None}
    path = tmp_path / "key"
    agent = host.create_identity(path)["agent_id"]

    def call(operation, *, agent_ids=None, profile=None):
        if operation == "keyed-profile-v1":
            assert sharded and agent_ids is None
            return publish(profile)
        assert operation == "profiles-by-id" and agent_ids == [agent]
        state["reads"] += 1
        if state["reads"] == 1:
            raise TimeoutError("lookup timed out")
        if state["reads"] < 4:
            return []
        return [state["record"]]

    def publish(profile):
        state["writes"] += 1
        state["record"] = {"holochain_agent_pubkey": "cell", "profile": profile}
        raise TimeoutError("publication timed out")

    client = types.SimpleNamespace(local_agent_pubkey=lambda: "cell", call=call)
    if not sharded:
        client.publish_peer_profile = publish
    monkeypatch.setattr(host.time, "sleep", lambda _: None)
    host.register_fresh_cell(client, path, agent, sharded=sharded)
    assert (state["reads"], state["writes"]) == (4, 1)
    state["record"]["holochain_agent_pubkey"] = "stranger"
    with pytest.raises(ValueError, match="conflicting identity binding"):
        host.register_fresh_cell(client, path, agent, sharded=sharded)
    assert state["writes"] == 1


def test_lab_registration_rejects_bad_key_and_does_not_retry_rejected_writes(host, tmp_path):
    path = tmp_path / "key"
    agent = host.create_identity(path)["agent_id"]
    published = []
    def reject(profile):
        published.append(profile)
        raise RuntimeError("application denied the operation")
    c = types.SimpleNamespace(local_agent_pubkey=lambda: "cell", call=lambda *a, **k: [],
                              publish_peer_profile=reject)
    with pytest.raises(ValueError, match="registration key"):
        host.register_fresh_cell(c, path, "another")
    with pytest.raises(RuntimeError, match="application denied"):
        host.register_fresh_cell(c, path, agent)
    assert len(published) == 1
