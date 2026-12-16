"""Private open trainer lifecycle. Script only conductor delivery, dashboard and source availability."""
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import join_open as join
from scripts.language.education_material import prepare
from test_open_admission import setup_network
from test_parallel_handover import Clock, Index
from velveteen import coordination as hc, enrollment, parallel_network
from velveteen.dataset import load_prepared_dataset
from velveteen.learning_control import LearningControl, exclusive
from velveteen.open_registry import OPEN_RULES
from velveteen.open_transfer import OpenTransfer
from velveteen.synchronization import SyncPolicy


@pytest.fixture
def lab(tmp_path, monkeypatch):
    net = setup_network(tmp_path / "authority")
    raw = json.loads((join.ROOT / "evidence/continuous-education-v1/network.json").read_text())["policy"]
    founders = net.policy["validators"]
    old = SyncPolicy.parse(dict(raw, members=founders, education_policy=net.policy["legacy"]))
    signed = SyncPolicy.parse(dict(raw, schema=4, members=founders, education_policy=net.policy))
    pin = enrollment.digest(old.export())
    clock, rows, calls = Clock(), defaultdict(list), []
    monkeypatch.setattr(parallel_network, "time", clock)
    control = SimpleNamespace(author="dedicated-author", lose_reply=False)
    root = tmp_path / "work" / "joined"
    token = tmp_path / "app.token"
    argv = ["--root", str(root), "--token", str(token), "--pin", pin, "--admin-port", "28620",
            "--app-port", "28621", "--alice", str(tmp_path / "alice"), "--readers", str(tmp_path / "readers"),
            "--timeout", "1"]

    class Bridge(Index):
        def __init__(self, author):
            super().__init__(author, rows, clock)
            self.local = net.index.as_agent(author)

        def local_agent_pubkey(self):
            return self.author

        def call(self, operation, **options):
            if operation in ("list-generation-votes", "publish-generation-vote"):
                return super().call(operation, **options)
            assert operation in ("profiles-by-id", "keyed-profile-v1")
            if operation == "profiles-by-id":
                assert len(options["agent_ids"]) == 1
            return self.local.call(operation, **options)

    transition = {k: v for k, v in net.policy.items() if k not in ("legacy", "endorsements")}
    for agent in founders:
        bridge = Bridge(net.clients[agent].local_agent_pubkey())
        hc.endorse(bridge, old, net.parent, transition, net.keys[agent])
        parallel_network.delegate(bridge, signed, net.ring, net.keys[agent], rules=OPEN_RULES)
    delegation = hc.topic(parallel_network.DOMAIN, "transition", enrollment.digest(signed.export()))

    class LocalClient(Bridge):
        def __init__(self, **options):
            assert options == dict(admin_url="ws://127.0.0.1:28620", app_url="ws://127.0.0.1:28621",
                                   token_file=token, checkpoint_sync=True, discovery_session=True)
            super().__init__(control.author)

        def call(self, operation, **options):
            calls.append(operation)
            assert operation != "publish-generation-vote"
            result = super().call(operation, **options)
            if operation == "keyed-profile-v1" and control.lose_reply:
                control.lose_reply = False
                raise TimeoutError("timed out after successful registration")
            return result

        def close(self):
            calls.append("closed")

    materials = {tmp_path / "alice" if k == "pg-alice-11" else tmp_path / "readers" / k: v
                 for k, v in join.SPLITS.items()}

    def load(path):
        if path in materials:
            return SimpleNamespace(manifest={"dataset_id": materials[path]})
        return load_prepared_dataset(path)

    def dashboard(ch, evaluation, alice, readers, stack, *, manual_port):
        assert manual_port == 8030 and not ch.registry.path.exists()
        assert tuple(load(p).manifest["dataset_id"] for p in evaluation) == signed.evaluation_datasets
        gate = LearningControl(ch.registry.path)
        stack.enter_context(exclusive(gate.owner))
        gate.bind(ch.agent, ch.registry)
        calls.append("manual dashboard")
        return SimpleNamespace(control=gate), None

    def observe(ch, learner):
        calls.append("serve")
        assert ch.key == root / "agent" and ch.network == signed
        return learner.control.current()

    def run(*extra):
        return join.join(join.parse(argv + list(extra)), prepare, dashboard)

    monkeypatch.setattr(join, "ROOT", tmp_path)
    monkeypatch.setattr(join, "load_prepared_dataset", load)
    monkeypatch.setattr(join, "HolochainClient", LocalClient)
    monkeypatch.setattr(OpenTransfer, "start", lambda self, client: calls.append("listener"))
    monkeypatch.setattr(join, "serve", observe)
    return SimpleNamespace(root=root, token=token, args=argv, run=run, rows=rows, delegation=delegation,
                           calls=calls, control=control, materials=materials)


def test_cli_refuses_unsafe_or_unrelated_paths_and_automatic_consent(lab):
    work = lab.root.parent
    work.mkdir()
    unrelated = work / "existing"
    unrelated.mkdir(mode=0o700)
    alias = work / "alias"
    alias.symlink_to(unrelated, target_is_directory=True)
    for extra in (["--resume"], ["--test-consent", "YES"], ["--seed", "seed"], ["--pin", "1234"],
                  ["--dashboard-port", "0"], ["--admin-port", "8888"], ["--app-port", "28620"],
                  ["--admin-port", "other:8906"], ["--timeout", "0"], ["--root", str(work)],
                  ["--root", str(unrelated)], ["--root", str(unrelated), "--resume"],
                  ["--root", str(alias / "new")], ["--root", str(work / ".." / "private")]):
        with pytest.raises(SystemExit):
            join.parse(lab.args + extra)
    assert not lab.calls


def test_only_pinned_dual_authority_and_approved_materials_allow_registration(lab):
    proof = lab.rows[lab.delegation].pop()
    with pytest.raises(TimeoutError):
        lab.run()
    lab.rows[lab.delegation].append(proof)
    with pytest.raises(TimeoutError):
        lab.run("--pin", enrollment.digest("untrusted"))
    assert not lab.root.exists() and "keyed-profile-v1" not in lab.calls
    lab.materials[next(iter(lab.materials))] = enrollment.digest("other reader")
    with pytest.raises(ValueError, match="unapproved"):
        lab.run()
    assert not lab.root.exists()


def test_stopped_by_default_and_preserves_identity_consent_and_pause_across_resume(lab):
    lab.control.lose_reply = True
    initial = lab.run()
    assert not initial["enabled"]
    assert lab.calls[:2] == ["list-generation-votes", "list-generation-votes"]
    assert lab.calls[-4:] == ["listener", "manual dashboard", "serve", "closed"]
    assert not (lab.root / "active.json").exists() and not (lab.root / "app.token").exists()
    key, marker = (lab.root / "agent").read_bytes(), (lab.root / join.MARKER).read_bytes()
    with pytest.raises(SystemExit):
        lab.run()
    gates = LearningControl(lab.root / "active.json")
    with exclusive(gates.owner):
        gates.set(True, initial["agent"])
    enabled = gates.current()
    assert enabled["enabled"] and lab.run("--resume") == enabled
    with exclusive(gates.owner):
        gates.set(False, initial["agent"], enabled["id"])
    stopped = gates.current()
    assert not stopped["enabled"] and lab.run("--resume") == stopped
    assert gates.pause.is_file() and (lab.root / "agent").read_bytes() == key
    assert (lab.root / join.MARKER).read_bytes() == marker and lab.calls.count("keyed-profile-v1") == 1


def test_wrong_conductor_changed_holdout_or_identity_cannot_resume(lab):
    lab.run()
    lab.calls.clear()
    lab.control.author = "different-author"
    with pytest.raises(ValueError, match="changed"):
        lab.run("--resume")
    lab.control.author = "dedicated-author"
    holdout = lab.root / "evaluation" / "reading" / "train.txt"
    original = holdout.read_bytes()
    holdout.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        lab.run("--resume")
    holdout.write_bytes(original)
    key = lab.root / "agent"
    original = key.read_bytes()
    key.write_bytes(b"0123456789abcdef" * 2)
    with pytest.raises(ValueError, match="changed"):
        lab.run("--resume")
    key.write_bytes(original)
    key.rename(lab.root / "preserved")
    key.symlink_to(lab.root / "preserved")
    with pytest.raises(SystemExit):
        lab.run("--resume")
    assert "keyed-profile-v1" not in lab.calls and "serve" not in lab.calls


def test_expired_keyed_profile_refreshes_without_replacing_identity_or_importing_a_registry(lab, monkeypatch):
    from velveteen import peer_transport

    clock = Clock()
    clock.now = 1_800_000_000
    monkeypatch.setattr(peer_transport, "time", clock)
    monkeypatch.setattr(join, "time", clock)
    initial = lab.run()
    clock.now += join.PROFILE_LIFETIME_SECONDS + 1
    assert lab.run("--resume") == initial
    assert lab.calls.count("keyed-profile-v1") == 2
    lab.calls.clear()
    (lab.root / "active.json").write_text(json.dumps({"version": 5, "policy": "foreign"}))
    with pytest.raises(ValueError, match="registry"):
        lab.run("--resume")
    assert "keyed-profile-v1" not in lab.calls and "listener" not in lab.calls
