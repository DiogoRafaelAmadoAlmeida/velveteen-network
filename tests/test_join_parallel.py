"""Disposable launcher checks. Only the local dashboard uses a real loopback socket."""
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.ci import join_parallel as join
from scripts.ci.verify_parallel import load
from velveteen import coordination, enrollment as en
from velveteen.identity import create_identity
from velveteen.learning_control import LearningControl
from velveteen.parallel_registry import ParallelRegistry
from velveteen.server import ContributionService
from velveteen.synchronization import SyncPolicy


TRIAL = Path(__file__).resolve().parents[1]/"evidence/parallel-v1/trial.json"
PIN = "sha256:a9113f7e20286c578f55dd539423f74c47b68240874f75482f961cb45efcd483"


@pytest.fixture
def args(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(join, "ROOT", root)
    return ["--root", str(root/"work"/"participant"), "--pin", PIN, "--token", str(root/"conductor.token"),
            "--admin-port", "36360", "--app-port", "36401", "--alice", str(root/"alice"),
            "--readers", str(root/"readers")]


def test_named_test_consent_and_ports(args):
    opts = join.parse(args)
    assert opts.test_consent is None and opts.dashboard_port == 8030
    assert join.parse(args + ["--rehearsal", "disposable-1", "--test-consent", "YES",
                              "--dashboard-port", "0"]).dashboard_port == 0
    for extra in (["--test-consent", "YES"], ["--rehearsal", "wrong/name", "--test-consent", "YES"],
                  ["--test-consent", "1"], ["--admin-port", "8888"], ["--app-port", "8889"],
                  ["--admin-port", "other:8887"], ["--dashboard-port", "0"], ["--app-port", "36360"],
                  ["--dashboard-port", "36401"], ["--pin", "f"*64], ["--application-ready-timeout", "0"]):
        with pytest.raises(SystemExit):
            join.parse(args + extra)


def test_refuse_reused_or_aliased_paths(args):
    base = join.ROOT/"work"
    used = base/"used"
    used.mkdir(parents=True)
    (base/"alias").symlink_to(used, target_is_directory=True)
    for path in (base, used, base/"alias"/"new", base/".."/"other", join.ROOT/"pilot"):
        with pytest.raises(SystemExit):
            join.parse(args + ["--root", str(path)])


def test_discovery_before_any_write_and_keyed_registration(args, monkeypatch):
    delegation = load(TRIAL)["delegation"]
    network = delegation["network"]
    policy = dict(network["education_policy"])
    old = dict(network, schema=3, education_policy=policy.pop("legacy"))
    proofs = policy.pop("endorsements")
    assert en.digest(old) == PIN
    events, profiles = [], []
    def records(client, at):
        if at == coordination.topic("policy", PIN):
            events.append("membership")
            return [("author", dict(transition_v1=dict(original=old, body=policy, signature=p))) for p in proofs]
        events.append("charter")
        return [("author", dict(charter=delegation["charter"], signature=p)) for p in delegation["endorsements"]]

    class LocalClient:
        def __init__(self, **options):
            assert options == dict(admin_url="ws://127.0.0.1:36360", app_url="ws://127.0.0.1:36401",
                                   token_file=join.ROOT/"conductor.token", checkpoint_sync=True)
        def local_agent_pubkey(self):
            return "here"
        def list_peer_profiles(self):
            events.append("author check")
            return []
        def call(self, operation, **payload):
            assert operation == "profiles-by-id" and len(payload["agent_ids"]) == 1
            events.append("keyed")
            return profiles
        def publish_peer_profile(self, profile):
            events.append("publish")
            profiles.append({"holochain_agent_pubkey": "here", "profile": profile})
        def close(self):
            events.append("closed")

    a = join.parse(args)
    data = {a.alice if k == "pg-alice-11" else a.readers/k: v for k,v in join.SPLITS.items()}
    for i, value in enumerate(network["evaluation_dataset_ids"]):
        data[a.root/"evaluation"/str(i)] = value
    monkeypatch.setattr(join, "load_prepared_dataset", lambda path: SimpleNamespace(manifest={"dataset_id":data[path]}))
    monkeypatch.setattr(join, "HolochainClient", LocalClient)
    monkeypatch.setattr(coordination, "records", records)
    def prepare(path):
        return [path/"0", path/"1"]

    def immediate(label, query, *p, **kw):
        result = query()
        if result is None:
            raise TimeoutError("missing delegated proof")
        return result

    actor = Mock()
    first = delegation["endorsements"].pop()
    with patch.object(join, "wait_for", side_effect=immediate):
        with pytest.raises(TimeoutError):
            join.join(a, prepare, actor)
    assert events == ["membership", "charter", "closed"] and not a.root.exists()
    delegation["endorsements"].append(first)
    events.clear()
    with patch.object(join, "check_completion", return_value={"stopped":True}):
        assert join.join(a, prepare, actor)["stopped"]
    assert events == ["membership", "charter", "author check", "keyed", "publish", "keyed", "closed"]
    settings = actor.call_args.kwargs
    assert settings["seed"] is None and settings["late"] == 2 and settings["rounds"] == 3
    assert settings["role"] == "train" and settings["rehearsal"].registry.path == a.root/"active.json"
    assert not settings["rehearsal"].automate and not (a.root/"app.token").exists()


def test_manual_dashboard_allows_consent_without_seed_and_preserves_stop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(join.ROOT/"scripts"/"ci"))
    import parallel_actor
    from run_parallel import prepare

    policy = load(TRIAL)["delegation"]
    net = SyncPolicy.parse(policy["network"])
    registry = ParallelRegistry(tmp_path/"active.json", net, policy["charter"], policy["endorsements"])
    key = tmp_path/"agent"
    agent = create_identity(key)["agent_id"]
    client = SimpleNamespace(admin_url="ws://127.0.0.1:36360", app_url="ws://127.0.0.1:36401",
                             token_path=tmp_path/"bound.token")
    channel = SimpleNamespace(registry=registry, network=net, client=client, key=key, agent=agent, root=tmp_path)
    peer = {"status":"connected", "agent_id":agent}
    rehearsal = join.Rehearsal(client, registry, 0, 30, False)
    real_authorize = rehearsal.authorize
    def authorize(node, request):
        assert node.web.contribution_service.token_file == client.token_path
        assert node.web.contribution_service.app_url == client.app_url
        assert not registry.path.exists()
        status = request(node)
        assert status["enabled"] and status["peer"] == peer and not status["job"]["enabled"]
        assert status["job"]["stats"]["proof_status"] == "unavailable"
        def user_click(label, query, *p, **kw):
            assert not query()
            assert request(node, {"confirm_share": True})["enabled"]
            assert query()
        # The manual path may only observe the operator's own dashboard action.
        with patch.object(join, "wait_for", side_effect=user_click):
            real_authorize(node, Mock(side_effect=AssertionError("automatic consent")))
    rehearsal.authorize = authorize
    with patch.object(ContributionService, "_managed_peer_status", return_value=peer), \
         patch.object(ContributionService, "peer_status", return_value=peer), ExitStack() as stack:
        learner, node = parallel_actor.start_dashboard(channel, prepare(tmp_path/"evaluation"),
                          tmp_path/"alice", tmp_path/"readers", stack, rehearsal=rehearsal)
        assert not learner.control.is_set() and not registry.path.exists()
        parallel_actor.stop_training(node)
        assert node.control.is_set()
    assert LearningControl(registry.path).is_set() and not registry.path.exists()


def test_no_automatic_restart_after_stop():
    control = Mock()
    control.current.return_value = {"id":"old", "enabled":False}
    control.is_set.return_value = True
    node = SimpleNamespace(control=control, web=SimpleNamespace(server_port=8030))
    rehearsal = join.Rehearsal(None, None, 0, 10, True)
    api = Mock(return_value={"enabled": True})
    with pytest.raises(InterruptedError):
        rehearsal.authorize(node, api)
    api.assert_called_once_with(node, {"confirm_share":True})
    control.current.side_effect = [{"id":"old", "enabled":False}, {"id":"new", "enabled":False}]
    rehearsal.automate = False
    with pytest.raises(InterruptedError):
        rehearsal.authorize(node, api)
    assert api.call_count == 1


def test_recheck_certified_history_and_durable_stop(tmp_path):
    trial = load(TRIAL)
    policy = trial["delegation"]
    registry = ParallelRegistry(tmp_path/"active.json", SyncPolicy.parse(policy["network"]),
                                policy["charter"], policy["endorsements"])
    auditor = next(a for a in trial["actors"].values() if a["role"] == "audit")
    history = [row["record"] for row in auditor["rounds"]]
    state = {"history": history, "active": history[-1]["manifest"]}
    report = trial["actors"]["trainer-9"]
    agent = report["agent"]
    control = LearningControl(registry.path)
    control.bind(agent, registry)
    measurement = tmp_path/"measurement.json"
    measurement.write_text(json.dumps(report))
    # Only public certificates exist in the fixture. The real registry also checks local weights.
    with patch.object(registry, "checked_training_state", return_value=state):
        with pytest.raises(ValueError, match="durable Stop"):
            join.check_completion(tmp_path, registry, agent)
        control.set(False, agent, control.current()["id"])
        assert join.check_completion(tmp_path, registry, agent)["inherited"]["generation"] == 2
        report["inherited"]["education"]["tokens"] += 1
        measurement.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="checkpoint"):
            join.check_completion(tmp_path, registry, agent)
