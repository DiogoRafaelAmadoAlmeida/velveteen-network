"""Operational checks using a temporary local pilot, simulated votes and no network."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest

from test_pilot_head import Fixture
from velveteen.dataset import prepare_dataset
from velveteen.identity import agent_id_from_public_key, load_identity, public_key_bytes
from velveteen.learning_control import LearningControl, exclusive
from velveteen.pilot import PilotPeer, configured_head, enroll, prepare, _VerifiedRegistry
from velveteen.pilot_votes import PilotVotes


@pytest.fixture
def local(tmp_path):
    trial = Fixture(tmp_path)
    trial.status = tmp_path / "network.json"
    prepare(trial.status, trial.seed)
    trial.head = configured_head(trial.status, trial.seed)
    trial.agent = agent_id_from_public_key(public_key_bytes(load_identity(trial.keys[0])))
    trial.control = LearningControl(trial.head.path)
    for name in ("training", "holdout"):
        source = tmp_path / (name + ".txt")
        source.write_text("\n\n".join(f"{name} sample {i}" for i in range(10)))
        trial.dataset = prepare_dataset(source, tmp_path / name, name, "CC0-1.0")["dataset_id"]
    trial.provision()
    trial.args = dict(status=trial.status, seed=trial.seed, policy_file=trial.root / "policy.json",
                      pin=(trial.root / "policy.sha256").read_text().strip(), identity=trial.keys[0],
                      dataset=tmp_path / "training", evaluation=[tmp_path / "holdout"], steps=2, threads=1)
    trial.peer = PilotPeer(trial.head, trial.keys[0], trial.agent)
    return trial


def test_preparation_does_not_authorize_or_reconfigure_a_running_standalone_session(local):
    with ExitStack() as stack:
        assert local.peer.refresh(None, {}, stack) is None
        assert local.peer.worker is local.peer.votes is None
        with exclusive(local.control.owner), pytest.raises(BlockingIOError):
            enroll(**local.args)
        for override in ({"pin": "sha256:" + "0" * 64}, {"dataset": local.args["evaluation"][0]},
                         {"evaluation": []}, {"threads": 10}):
            with pytest.raises(ValueError):
                enroll(**{**local.args, **override})
        assert not local.control.registration.exists() and not local.head.path.exists()
        assert prepare(local.status, local.seed)["status"] == "waiting_for_policy"
        assert not enroll(**local.args)["training_enabled"]
        with pytest.raises(ValueError, match="preserve"):
            enroll(**local.args)
        assert local.control.is_set()


def test_enrollment_binds_once_and_cannot_start_without_an_unambiguous_profile(local):
    enroll(**local.args)
    client = Mock()
    client.local_agent_pubkey.return_value = "author"
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="unambiguous"):
            local.peer.refresh(client, {}, stack)
        assert local.peer.worker is None
        active = local.peer.refresh(client, {local.agent: {"holochain_agent_pubkey": "author"}}, stack)
        assert active["generation"] == 0 and local.control.is_set()
        assert isinstance(local.peer.votes, PilotVotes)
        local.peer.tick(client, None, None, active)
        client.call.assert_not_called()
        assert local.control.job()["worker_online"]
    assert not local.control.job()["worker_online"]


def test_delayed_approval_can_finish_after_stop_without_another_training_step(local, tmp_path):
    enroll(**local.args)
    local.registry = _VerifiedRegistry(local.head)
    active = local.head.read()["active"]
    run, manifest, approvals = local.candidate("rounds/" + active["model_id"][7:] + "/candidate")
    own, other = ({"manifest": manifest, "approval": vote} for vote in approvals)
    worker = SimpleNamespace(root=tmp_path / "rounds", registry=local.registry, tick=Mock())
    local.peer.worker = worker
    votes = local.peer.votes = Mock()
    votes.pending_approval.return_value = own
    votes.rows.return_value = []
    local.peer.tick(None, None, None, active)
    assert local.head.read()["active"] == active
    votes.rows.return_value = [{"envelope_json": json.dumps(other)}]
    local.peer.tick(None, None, None, active)
    assert local.head.read()["active"]["run"] == str(run)
    assert local.control.is_set()
    worker.tick.assert_not_called()
    votes.exchange.assert_not_called()
    # A local rollback keeps the signed history and cannot re-activate a saved decision.
    local.registry.rollback(active["model_id"])
    local.peer.tick(None, None, None, active)
    assert local.head.read()["pilot_status"] == "rolled_back"
