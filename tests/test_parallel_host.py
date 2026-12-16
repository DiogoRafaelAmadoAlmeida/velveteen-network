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
